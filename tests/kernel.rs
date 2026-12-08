//! The stack kernel (`kernel::Kernel`), in `f64` and `f32`, against the pieces it joins: `ClothSim` for the step,
//! `triangle_plane` for a row that reads a cloth below, and `surface::band` and `blend_plane` for a row on the skin.
//! Each test drives the same windows by hand, one cloth at a time, and expects the kernel's states and planes bit for
//! bit: what is under test is the wiring (which cloth's positions before and after the window a row reads, which end of
//! the window the surface is picked at and planed at, what a window's start and end are after `advance`), not the
//! arithmetic, which the goldens pin.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy_drape::kernel::{ClothInput, Kernel, KernelError, SimRead, SkinRows, SurfaceInput};
use bevy_drape::surface::{Bvh, Candidate, Posed, Topology, band, blend_plane};
use bevy_drape::{ClothSim, Pose, Real, Rig, RigArrays, State, triangle_plane};

/// Particle 0 is a pin; 1, 2 and 3 hang from it. Every free particle has a backstop row, each a plane of offset 0.
fn rig<T: Real>(name: &str, y: f64) -> RigArrays<T> {
    let v = |x: f64| T::from_f64(x);
    let p = |x: f64, z: f64| [v(x), v(y), v(z)];
    RigArrays {
        name: name.into(),
        damping_per_s: v(2.0),
        gravity_mps2: [v(0.0), v(0.0), v(-9.81)],
        rest: vec![p(0.0, 0.0), p(0.0, -0.1), p(0.1, -0.1), p(0.1, -0.2)],
        inverse_mass: vec![v(0.0), v(100.0), v(100.0), v(100.0)],
        distance_pairs: vec![[0, 1], [2, 3], [1, 2]],
        distance_rest_m: vec![v(0.1); 3],
        distance_compliance: vec![v(1e-6); 3],
        distance_colour_ends: vec![2, 3],
        bend_ids: vec![[1, 2, 0, 3]],
        bend_k: vec![[v(1.0), v(1.0), v(-1.0), v(-1.0)]],
        bend_rest_m: vec![[v(0.0); 3]],
        bend_compliance: vec![v(0.1)],
        bend_colour_ends: vec![1],
        tether_particle: vec![1, 2, 3],
        tether_anchor: vec![0, 0, 0],
        tether_length_m: vec![v(0.11), v(0.15), v(0.25)],
        max_distance_particle: vec![],
        max_distance_m: vec![],
        backstop_particle: vec![1, 2, 3],
        backstop_offset_m: vec![v(0.0); 3],
        ceiling_particle: vec![],
        ceiling_standoff_m: vec![],
        capsule_radius_a_m: vec![],
        capsule_radius_b_m: vec![],
        sphere_radius_m: vec![],
    }
}

const TRIANGLES: [[u32; 3]; 1] = [[1, 2, 3]];

/// The pose of a window in which the pin moves by `dx`, and the rest stays at rest.
fn pose<T: Real>(rig: &Rig<T>, dx: f64) -> Pose<T> {
    let mut pose = Pose::zeros(rig);
    pose.target = rig.arrays().rest.clone();
    pose.target[0][0] = pose.target[0][0] + T::from_f64(dx);
    pose
}

fn cloth<T: Real>(
    name: &str,
    y: f64,
    skin_rows: Option<SkinRows<T>>,
    sim_rows: Vec<SimRead<T>>,
) -> ClothInput<T, ()> {
    ClothInput {
        name: name.into(),
        cloth: (),
        rig: rig(name, y),
        triangles: TRIANGLES.to_vec(),
        skin_rows,
        sim_rows,
        ceiling: None,
    }
}

fn reads_below<T: Real>() -> Vec<SimRead<T>> {
    [(0, [0.5, 0.25, 0.25], 0.01), (1, [0.25, 0.5, 0.25], 0.02), (2, [0.2, 0.3, 0.5], 0.0)]
        .into_iter()
        .map(|(row, w, standoff)| SimRead {
            row,
            cloth: 0,
            triangle: 0,
            weights: w.map(T::from_f64),
            standoff: T::from_f64(standoff),
        })
        .collect()
}

/// A cape over a skirt, the cape's three rows reading the skirt's one triangle, windows one after the other: the
/// kernel's states and planes equal what two `ClothSim`s make when the cape's poses are given the skirt's triangle
/// before and after the skirt stepped.
fn a_cloth_reads_the_cloth_below_at_both_ends_of_the_window<T: Real>() {
    let mut kernel: Kernel<T, ()> =
        Kernel::new(vec![cloth("skirt", 0.0, None, vec![]), cloth("cape", 0.05, None, reads_below())], None)
            .unwrap();
    let rigs = [Rig::new(rig::<T>("skirt", 0.0)).unwrap(), Rig::new(rig::<T>("cape", 0.05)).unwrap()];
    let mut sims = [ClothSim::new(rigs[0].clone()), ClothSim::new(rigs[1].clone())];
    let mut states = [State::at_rest(&rigs[0]), State::at_rest(&rigs[1])];
    let mut previous = [pose(&rigs[0], 0.0), pose(&rigs[1], 0.0)];
    for (window, dx) in [0.01, -0.02, 0.03, 0.0].into_iter().enumerate() {
        let next = [pose(&rigs[0], dx), pose(&rigs[1], -dx)];
        for (layer, (before, after)) in kernel.layers_mut().iter_mut().zip(previous.iter().zip(&next)) {
            layer.prev.clone_from(before);
            layer.next.clone_from(after);
        }
        kernel.step(8).unwrap();

        // By hand: the skirt first, then the cape with the planes of the skirt's triangle at both ends.
        let skirt_before = states[0].x.clone();
        sims[0].step_substeps(&mut states[0], &previous[0], &next[0], 8).unwrap();
        let (mut start, mut end) = (previous[1].clone(), next[1].clone());
        for (pose, x) in [(&mut start, &skirt_before), (&mut end, &states[0].x)] {
            for read in reads_below::<T>() {
                let [a, b, c] = TRIANGLES[0].map(|i| x[i as usize]);
                let (point, normal) = triangle_plane(a, b, c, read.weights, read.standoff).unwrap();
                pose.backstop_position[read.row as usize] = point;
                pose.backstop_normal[read.row as usize] = normal;
            }
        }
        sims[1].step_substeps(&mut states[1], &start, &end, 8).unwrap();

        let layers = kernel.layers();
        assert!(layers[0].state == states[0] && layers[1].state == states[1], "window {window}");
        assert!(layers[1].window() == (&start, &end), "window {window}");
        kernel.advance();
        previous = next;
        assert!(kernel.layers()[1].pose() == &previous[1], "the pose after advance is the window's end");
    }
}

#[test]
fn f64_a_cloth_reads_the_cloth_below_at_both_ends_of_the_window() {
    a_cloth_reads_the_cloth_below_at_both_ends_of_the_window::<f64>();
}

#[test]
fn f32_a_cloth_reads_the_cloth_below_at_both_ends_of_the_window() {
    a_cloth_reads_the_cloth_below_at_both_ends_of_the_window::<f32>();
}

/// The skin surface: two triangles in the plane y = `lift` facing +y over x in -0.1..0.4 (a sheet the cape's
/// particles hover over).
fn surface_at(lift: f64) -> Vec<[f64; 3]> {
    vec![[-0.1, lift, 0.1], [0.4, lift, 0.1], [0.4, lift, -0.5], [-0.1, lift, -0.5]]
}

const SURFACE_TRIANGLES: [[u32; 3]; 2] = [[0, 2, 1], [0, 3, 2]];

fn skin_rows<T: Real>() -> SkinRows<T> {
    SkinRows {
        surface_triangles: 2,
        rows: vec![0, 1, 2],
        standoff: vec![T::from_f64(0.004), T::from_f64(0.006), T::from_f64(0.0)],
    }
}

fn posed_surface<T: Real>(lift: f64) -> Vec<[T; 3]> {
    surface_at(lift).iter().map(|p| p.map(T::from_f64)).collect()
}

/// A cape whose rows read the skin surface, which rises between the window's two ends: the window's start plane is on
/// the surface at the start and its end plane on the surface at the end, both for the triangles that the particles
/// (where they were at the window's start) find nearest on the surface at the window's end.
fn a_cloth_on_the_skin_is_planed_at_both_ends_of_the_window<T: Real>() {
    let pick_band = T::from_f64(1.0e-3);
    let area = T::from_f64(1.0e-9);
    let rest: Vec<[f32; 3]> = surface_at(0.0).iter().map(|p| p.map(|c| c as f32)).collect();
    let surface = SurfaceInput {
        triangles: SURFACE_TRIANGLES.to_vec(),
        rest: rest.clone(),
        pick_band,
        normal_area_min: area,
    };
    let mut kernel: Kernel<T, ()> =
        Kernel::new(vec![cloth("cape", 0.05, Some(skin_rows()), vec![])], Some(surface)).unwrap();
    assert_eq!(kernel.reader(), Some(0));
    let topology = Topology::new(SURFACE_TRIANGLES.to_vec(), 4);
    let bvh = Bvh::build(&topology, &rest);
    let cape = Rig::new(rig::<T>("cape", 0.05)).unwrap();
    let mut sim = ClothSim::new(cape.clone());
    let mut state = State::at_rest(&cape);
    let mut candidates: Vec<Candidate<T>> = Vec::new();
    let mut lift = 0.0;
    for window in 0..4 {
        let next_lift = lift + 0.01 * f64::from(window + 1);
        let (first, last) = (pose(&cape, 0.0), pose(&cape, 0.01));
        kernel.layers_mut()[0].prev.clone_from(&first);
        kernel.layers_mut()[0].next.clone_from(&last);
        kernel.prev_surface_mut().unwrap().copy_from_slice(&posed_surface::<T>(lift));
        kernel.next_surface_mut().unwrap().copy_from_slice(&posed_surface::<T>(next_lift));
        kernel.refit_prev().unwrap();
        kernel.refit_next().unwrap();
        let before = state.x.clone();
        kernel.step(8).unwrap();

        // By hand: the band on the surface at the window's end, the planes on each end's vertices.
        let at = |lift: f64| -> Posed<T> {
            let mut posed = Posed::new(4, &bvh);
            posed.vertices = posed_surface(lift);
            posed.refit(&topology, &bvh).unwrap();
            posed
        };
        let (start_surface, end_surface) = (at(lift), at(next_lift));
        let (mut start, mut end) = (first.clone(), last.clone());
        let standoff = skin_rows::<T>().standoff;
        for row in 0..3 {
            let p = before[cape.arrays().backstop_particle[row] as usize];
            band(&topology, &bvh, &end_surface, p, pick_band, 2, None, &mut candidates).unwrap();
            let on = |s: &Posed<T>| {
                blend_plane(&topology, &s.vertices, &candidates, 2, standoff[row], p, area).unwrap()
            };
            (start.backstop_position[row], start.backstop_normal[row]) = on(&start_surface);
            (end.backstop_position[row], end.backstop_normal[row]) = on(&end_surface);
        }
        sim.step_substeps(&mut state, &start, &end, 8).unwrap();

        let layer = &kernel.layers()[0];
        assert!(layer.state == state, "window {window}");
        assert!(layer.window() == (&start, &end), "window {window}");
        // The surface rose by `next_lift - lift`, so the end plane stands that much higher than the start one.
        let rise = end.backstop_position[0][1].to_f64() - start.backstop_position[0][1].to_f64();
        assert!((rise - (next_lift - lift)).abs() < 1e-5, "rise {rise}");
        kernel.advance();
        lift = next_lift;
        // The window's end is the next one's start, bit for bit.
        assert!(kernel.prev_surface().unwrap() == posed_surface::<T>(lift).as_slice());
    }
}

#[test]
fn f64_a_cloth_on_the_skin_is_planed_at_both_ends_of_the_window() {
    a_cloth_on_the_skin_is_planed_at_both_ends_of_the_window::<f64>();
}

#[test]
fn f32_a_cloth_on_the_skin_is_planed_at_both_ends_of_the_window() {
    a_cloth_on_the_skin_is_planed_at_both_ends_of_the_window::<f32>();
}

#[test]
fn a_cloth_that_reads_the_skin_needs_a_surface_with_triangles() {
    for surface in [
        None,
        Some(SurfaceInput { triangles: vec![], rest: vec![], pick_band: 1e-3_f64, normal_area_min: 1e-9 }),
    ] {
        let error = Kernel::new(vec![cloth("cape", 0.05, Some(skin_rows()), vec![])], surface).unwrap_err();
        assert_eq!(error, KernelError::NoSurface { cloth: "cape".into() });
    }
}

#[test]
fn a_collapsed_triangle_of_the_cloth_below_is_refused_by_the_cloths_it_names() {
    let mut kernel: Kernel<f64, ()> =
        Kernel::new(vec![cloth("skirt", 0.0, None, vec![]), cloth("cape", 0.05, None, reads_below())], None)
            .unwrap();
    // The skirt's three free particles at one point: the triangle the cape reads has no area at the window's start.
    let at = kernel.layers()[0].state.x[1];
    kernel.layers_mut()[0].state.x[2] = at;
    kernel.layers_mut()[0].state.x[3] = at;
    let error = kernel.step(1).unwrap_err();
    assert_eq!(error, KernelError::Surface { cloth: "cape".into(), below: "skirt".into() });
}

#[test]
fn a_surface_triangle_of_no_area_is_refused_when_the_surface_is_fitted() {
    let mut kernel: Kernel<f64, ()> = Kernel::new(
        vec![cloth("cape", 0.05, Some(skin_rows()), vec![])],
        Some(SurfaceInput {
            triangles: SURFACE_TRIANGLES.to_vec(),
            rest: surface_at(0.0).iter().map(|p| p.map(|c| c as f32)).collect(),
            pick_band: 1e-3,
            normal_area_min: 1e-9,
        }),
    )
    .unwrap();
    kernel.next_surface_mut().unwrap().fill([0.0; 3]);
    let error = kernel.refit_next().unwrap_err();
    assert!(matches!(error, KernelError::Pick { ref cloth, .. } if cloth == "surface"), "{error}");
    assert!(error.to_string().contains("collapsed to zero area"), "{error}");
}
