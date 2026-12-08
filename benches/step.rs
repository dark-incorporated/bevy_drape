//! The bench of plan section 3.1, with every constraint type: milliseconds per 60 Hz frame (8 substeps, one
//! character's cloth, one thread) at the proxy sizes of plan section 8.3.
//!
//! `cargo bench --bench step` (release profile). A hanging patch, `columns x rows` particles 3 cm apart, row 0
//! pinned and swaying 5 cm at 1 Hz, with:
//!
//! * distance constraints on every grid edge and one alternating diagonal of every cell,
//! * Bergou bend stencils on every interior edge (cotangent weights, the 0.47 diagonal weight, the rest residual),
//! * a tether on every free particle, a max-distance sphere and a backstop row on every free particle,
//! * and, in the second and third scenarios, 16 vertical capsules of radius 5 cm spread across the cloth's width,
//!   either 0.5 m behind it (`apart`: every particle is tested, none is pushed) or 3 cm behind it (`touching`: the
//!   cloth lies on them and is pushed out at every substep).
//!
//! A second table times the stack's step ([`Kernel`], what golem's evaluator runs for a lane-frame in `f64`) on the
//! same patch with no colliders: every backstop row a skin row, picked on a flat skin surface 3 cm behind the cloth,
//! and then the same with a ceiling (spec 4.3) on every free particle, picked on a flat layer 3 cm in front of it,
//! wound inward. Each surface is a grid of 1 cm cells reaching 10 cm past the patch; each frame writes and refits both
//! as a caller that poses them does. A ceiling row adds a pick on the ceiling and, at each end of the window, three
//! blended planes (the backstop's and its own at standoff 0 for the pinch rule, and its own at its share of the
//! standoff), so the difference of the two rows is what a ceiling costs.
//!
//! The lattice is built here, not read from the Python reference (its builder is the reference's job), so the
//! constraint counts are checked against the plan's: 14 x 14 has 533 distance rows and 481 stencils.
//!
//! Each figure is the best of [`REPEATS`] runs of [`FRAMES`] frames after [`WARMUP_FRAMES`] warm-up frames, with the
//! median beside it: the machine runs other jobs, and the best is the figure they touch least.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy_drape::kernel::{CeilingInput, ClothInput, Kernel, SkinRows, SurfaceInput};
use bevy_drape::{ClothSim, Pose, Real, Rig, RigArrays, State};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

/// Particle spacing, metres.
const SPACING_M: f64 = 0.03;
/// Compliance of a distance row, m/N (the reference's `STRETCH_COMPLIANCE_M_PER_N`).
const STRETCH_COMPLIANCE_M_PER_N: f64 = 1.0e-6;
/// Bending stiffness (the reference's `BEND_STIFFNESS_J`).
const BEND_STIFFNESS_J: f64 = 1.0e-3;
/// The weight of a stencil on a diagonal (the reference's `BEND_DIAGONAL_WEIGHT`).
const BEND_DIAGONAL_WEIGHT: f64 = 0.47;
/// Areal density, kg/m^2 (the reference's `AREAL_DENSITY_KG_M2`).
const AREAL_DENSITY_KG_M2: f64 = 0.2;
/// The tether slack (the reference's `TETHER_SLACK`).
const TETHER_SLACK: f64 = 1.02;
/// The radius of every max-distance sphere, metres.
const MAX_DISTANCE_M: f64 = 0.15;
/// Capsules in the colliding scenarios.
const CAPSULES: usize = 16;
/// Capsule radius, metres.
const CAPSULE_RADIUS_M: f64 = 0.05;
/// Warm-up frames before timing.
const WARMUP_FRAMES: usize = 60;
/// Frames in one timed run.
const FRAMES: usize = 60;
/// Timed runs.
const REPEATS: usize = 9;
/// Frames of the pins' sway, one period at 60 Hz.
const SWAY_FRAMES: usize = 60;
/// The pins' sway amplitude, metres.
const SWAY_M: f64 = 0.05;
/// The skin surface's and the ceiling's grid cell, metres: the order of a body mesh's edges near a cloth.
const SURFACE_CELL_M: f64 = 0.01;
/// How far each surface reaches past the patch on every side, metres.
const SURFACE_MARGIN_M: f64 = 0.10;
/// How far the skin surface lies behind the cloth and the ceiling in front of it, metres.
const SURFACE_GAP_M: f64 = 0.03;
/// Every skin row's and ceiling row's standoff, metres (golem's `GROOVE_STANDOFF_M`: 10 mm each).
const STANDOFF_M: f64 = 0.01;
/// The pick band, metres (golem's `PICK_BAND_M`).
const PICK_BAND_M: f64 = 1e-3;
/// The shortest sum of area-weighted normals that is a vertex normal, m^2 (golem's `VERTEX_NORMAL_MIN_M2`).
const VERTEX_NORMAL_MIN_M2: f64 = 1e-14;

#[derive(Clone, Copy, PartialEq)]
enum Scenario {
    Free,
    Apart,
    Touching,
}

struct Case {
    arrays: RigArrays<f64>,
    poses: Vec<Pose<f64>>,
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The cotangent of the angle at `p` of the triangle `(p, a, b)`.
fn cot(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let (x, y) = (sub(a, p), sub(b, p));
    let c = cross(x, y);
    dot(x, y) / dot(c, c).sqrt()
}

fn area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let n = cross(sub(b, a), sub(c, a));
    0.5 * dot(n, n).sqrt()
}

/// Rows sorted by a greedy colouring (the reference's: the smallest colour no particle of the row has used), and
/// the exclusive end of each colour.
fn colour<const W: usize>(rows: &[[u32; W]]) -> (Vec<usize>, Vec<u32>) {
    let mut used = vec![0u64; rows.iter().flatten().max().map_or(0, |&m| m as usize + 1)];
    let mut colours = Vec::with_capacity(rows.len());
    for row in rows {
        let taken = row.iter().fold(0u64, |t, &i| t | used[i as usize]);
        let chosen = taken.trailing_ones();
        assert!(chosen < 64, "more than 64 colours");
        for &i in row {
            used[i as usize] |= 1 << chosen;
        }
        colours.push(chosen as usize);
    }
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by_key(|&r| colours[r]);
    let count = colours.iter().max().map_or(0, |&m| m + 1);
    let mut ends = vec![0u32; count];
    for &c in &colours {
        ends[c] += 1;
    }
    for c in 1..count {
        ends[c] += ends[c - 1];
    }
    (order, ends)
}

fn build(columns: usize, rows: usize, scenario: Scenario) -> Case {
    let n = columns * rows;
    let at = |i: usize, j: usize| (j * columns + i) as u32;
    let rest: Vec<[f64; 3]> = (0..n)
        .map(|k| [(k % columns) as f64 * SPACING_M, 0.0, -((k / columns) as f64) * SPACING_M])
        .collect();

    let mut triangles: Vec<[u32; 3]> = Vec::new();
    for j in 0..rows - 1 {
        for i in 0..columns - 1 {
            if (i + j) % 2 == 0 {
                triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            } else {
                triangles.push([at(i, j), at(i + 1, j), at(i, j + 1)]);
                triangles.push([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
    }
    let mut owners: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (t, tri) in triangles.iter().enumerate() {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            owners.entry((a.min(b), a.max(b))).or_default().push(t);
        }
    }

    // Distance constraints: every edge.
    let pairs: Vec<[u32; 2]> = owners.keys().map(|&(a, b)| [a, b]).collect();
    let (order, distance_colour_ends) = colour(&pairs);
    let distance_pairs: Vec<[u32; 2]> = order.iter().map(|&r| pairs[r]).collect();
    let distance_rest_m: Vec<f64> = distance_pairs
        .iter()
        .map(|p| {
            dot(sub(rest[p[0] as usize], rest[p[1] as usize]), sub(rest[p[0] as usize], rest[p[1] as usize]))
                .sqrt()
        })
        .collect();

    // Bend stencils: every edge two triangles share.
    let mut ids = Vec::new();
    let mut k_all = Vec::new();
    let mut residuals = Vec::new();
    let mut compliance = Vec::new();
    for (&(u, v), shared) in &owners {
        if shared.len() != 2 {
            continue;
        }
        let opposite = |t: usize| *triangles[t].iter().find(|&&w| w != u && w != v).unwrap();
        let (w2, w3) = (opposite(shared[0]), opposite(shared[1]));
        let x = |i: u32| rest[i as usize];
        let (x0, x1, x2, x3) = (x(u), x(v), x(w2), x(w3));
        let (ca, cb, cc, cd) = (cot(x0, x1, x2), cot(x1, x0, x2), cot(x0, x1, x3), cot(x1, x0, x3));
        let k = [cb + cd, ca + cc, -ca - cb, -cc - cd];
        let r = [0, 1, 2].map(|a| ((k[0] * x0[a] + k[1] * x1[a]) + k[2] * x2[a]) + k[3] * x3[a]);
        let area_weight = 3.0 / (area(x0, x1, x2) + area(x0, x1, x3));
        let diagonal =
            (u as usize % columns != v as usize % columns) && (u as usize / columns != v as usize / columns);
        let class = if diagonal { BEND_DIAGONAL_WEIGHT } else { 1.0 };
        ids.push([u, v, w2, w3]);
        k_all.push(k);
        residuals.push(r);
        compliance.push(1.0 / ((BEND_STIFFNESS_J * area_weight) * class));
    }
    let (order, bend_colour_ends) = colour(&ids);

    // Pins: row 0. Everything else is free, with its tributary mass.
    let mass = AREAL_DENSITY_KG_M2 * SPACING_M * SPACING_M;
    let inverse_mass: Vec<f64> = (0..n).map(|k| if k < columns { 0.0 } else { 1.0 / mass }).collect();
    let free: Vec<u32> = (columns as u32..n as u32).collect();
    let capsules = if scenario == Scenario::Free { 0 } else { CAPSULES };
    let arrays = RigArrays {
        name: format!("bench {columns}x{rows}"),
        damping_per_s: 2.0,
        gravity_mps2: [0.0, 0.0, -9.81],
        rest: rest.clone(),
        inverse_mass,
        distance_compliance: vec![STRETCH_COMPLIANCE_M_PER_N; distance_pairs.len()],
        distance_pairs,
        distance_rest_m,
        distance_colour_ends,
        bend_ids: order.iter().map(|&r| ids[r]).collect(),
        bend_k: order.iter().map(|&r| k_all[r]).collect(),
        bend_rest_m: order.iter().map(|&r| residuals[r]).collect(),
        bend_compliance: order.iter().map(|&r| compliance[r]).collect(),
        bend_colour_ends,
        tether_particle: free.clone(),
        tether_anchor: free.iter().map(|&k| k % columns as u32).collect(),
        tether_length_m: free
            .iter()
            .map(|&k| (k as usize / columns) as f64 * SPACING_M * TETHER_SLACK)
            .collect(),
        max_distance_particle: free.clone(),
        max_distance_m: vec![MAX_DISTANCE_M; free.len()],
        backstop_particle: free.clone(),
        backstop_offset_m: vec![0.0; free.len()],
        ceiling_particle: vec![],
        ceiling_standoff_m: vec![],
        capsule_radius_a_m: vec![CAPSULE_RADIUS_M; capsules],
        capsule_radius_b_m: vec![CAPSULE_RADIUS_M; capsules],
        sphere_radius_m: vec![],
    };

    // The poses: the pins sway; the backstop plane is 3 cm behind the cloth; the capsules stand still.
    let width = (columns - 1) as f64 * SPACING_M;
    let height = (rows - 1) as f64 * SPACING_M;
    let behind = if scenario == Scenario::Touching { -0.03 } else { -0.5 };
    let capsule_a: Vec<[f64; 3]> =
        (0..capsules).map(|c| [width * c as f64 / (CAPSULES - 1) as f64, behind, -0.05 * height]).collect();
    let capsule_b: Vec<[f64; 3]> = capsule_a.iter().map(|a| [a[0], a[1], -0.95 * height]).collect();
    let still = Pose {
        target: rest,
        backstop_position: vec![[0.0, -0.03, 0.0]; free.len()],
        backstop_normal: vec![[0.0, 1.0, 0.0]; free.len()],
        capsule_a,
        capsule_b,
        sphere_centre: vec![],
        ceiling_position: vec![],
        ceiling_normal: vec![],
    };
    let poses = (0..=SWAY_FRAMES)
        .map(|f| {
            let sway = SWAY_M * (2.0 * std::f64::consts::PI * f as f64 / SWAY_FRAMES as f64).sin();
            let mut pose = still.clone();
            for pin in &mut pose.target[..columns] {
                pin[0] += sway;
            }
            pose
        })
        .collect();
    Case { arrays, poses }
}

/// Milliseconds a frame: best and median of [`REPEATS`] runs of [`FRAMES`] frames.
fn time<T: bevy_drape::Real>(rig: Rig<T>, poses: &[Pose<T>]) -> (f64, f64) {
    let mut state = State::at_rest(&rig);
    let mut sim = ClothSim::new(rig);
    let mut frame = 0usize;
    let mut run = |state: &mut State<T>, frames: usize| {
        let start = Instant::now();
        for _ in 0..frames {
            let (a, b) = (frame % SWAY_FRAMES, frame % SWAY_FRAMES + 1);
            let report = sim.step_frame(state, &poses[a], &poses[b]).unwrap();
            black_box(report);
            frame += 1;
        }
        start.elapsed().as_secs_f64() * 1000.0 / frames as f64
    };
    run(&mut state, WARMUP_FRAMES);
    let mut runs: Vec<f64> = (0..REPEATS).map(|_| run(&mut state, FRAMES)).collect();
    black_box(&state);
    runs.sort_by(f64::total_cmp);
    (runs[0], runs[REPEATS / 2])
}

/// A flat grid of [`SURFACE_CELL_M`] cells in the plane `y`, over `x` in `xs` and `z` in `zs`; its triangles' normals
/// point `+y` (`toward_plus_y`) or `-y`.
fn grid(y: f64, xs: (f64, f64), zs: (f64, f64), toward_plus_y: bool) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let ((x0, x1), (z0, z1)) = (xs, zs);
    let (nx, nz) = (((x1 - x0) / SURFACE_CELL_M).ceil() as u32, ((z1 - z0) / SURFACE_CELL_M).ceil() as u32);
    let vertices = (0..=nz)
        .flat_map(|j| {
            (0..=nx).map(move |i| {
                let (x, z) = (x0 + f64::from(i) * SURFACE_CELL_M, z1 - f64::from(j) * SURFACE_CELL_M);
                [x as f32, y as f32, z as f32]
            })
        })
        .collect();
    let at = |i: u32, j: u32| j * (nx + 1) + i;
    let mut triangles = Vec::new();
    for j in 0..nz {
        for i in 0..nx {
            // `(a, b, c)`, `b` along +x from `a` and `c` along -z, faces +y.
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
            if toward_plus_y {
                triangles.extend([[a, b, c], [b, d, c]]);
            } else {
                triangles.extend([[a, c, b], [b, c, d]]);
            }
        }
    }
    (vertices, triangles)
}

/// A stack of one cloth: [`build`]'s free patch, every backstop row a skin row on a skin surface behind it, with a
/// ceiling on every free particle in front of it if `ceiling`. Also its poses, and the two surfaces' vertices.
type Stack<T> = (Kernel<T, ()>, Vec<Pose<T>>, Vec<[f32; 3]>, Option<Vec<[f32; 3]>>);

fn stack<T: Real>(columns: usize, rows: usize, ceiling: bool) -> Stack<T> {
    let case = build(columns, rows, Scenario::Free);
    let mut arrays = case.arrays;
    let free = arrays.backstop_particle.clone();
    if ceiling {
        arrays.ceiling_particle = free.clone();
        arrays.ceiling_standoff_m = vec![STANDOFF_M; free.len()];
    }
    let rig: Rig<T> = Rig::new(arrays).unwrap().cast().unwrap();
    let poses: Vec<Pose<T>> = case
        .poses
        .into_iter()
        .map(|mut p| {
            if ceiling {
                p.ceiling_position.clone_from(&p.backstop_position);
                p.ceiling_normal.clone_from(&p.backstop_normal);
            }
            p.cast()
        })
        .collect();
    let xs = (-SURFACE_MARGIN_M, (columns - 1) as f64 * SPACING_M + SURFACE_MARGIN_M);
    let zs = (-((rows - 1) as f64) * SPACING_M - SURFACE_MARGIN_M, SURFACE_MARGIN_M);
    let (body, body_triangles) = grid(-SURFACE_GAP_M, xs, zs, true);
    let (layer, layer_triangles) = grid(SURFACE_GAP_M, xs, zs, false);
    let input = ClothInput {
        name: format!("bench {columns}x{rows}"),
        cloth: (),
        rig: rig.arrays().clone(),
        triangles: vec![],
        skin_rows: Some(SkinRows {
            surface_triangles: body_triangles.len() as u32,
            rows: (0..free.len() as u32).collect(),
            standoff: vec![T::from_f64(STANDOFF_M); free.len()],
        }),
        sim_rows: vec![],
        ceiling: ceiling.then(|| CeilingInput {
            triangles: layer_triangles,
            rest: layer.clone(),
            pick_band: T::from_f64(PICK_BAND_M),
            normal_area_min: T::from_f64(VERTEX_NORMAL_MIN_M2),
        }),
    };
    let surface = SurfaceInput {
        triangles: body_triangles,
        rest: body.clone(),
        pick_band: T::from_f64(PICK_BAND_M),
        normal_area_min: T::from_f64(VERTEX_NORMAL_MIN_M2),
    };
    let kernel = Kernel::new(vec![input], Some(surface)).unwrap();
    (kernel, poses, body, ceiling.then_some(layer))
}

/// Writes `rest` into `out`, widened to `T`.
fn pose_surface<T: Real>(rest: &[[f32; 3]], out: &mut [[T; 3]]) {
    for (o, v) in out.iter_mut().zip(rest) {
        *o = v.map(|c| T::from_f64(f64::from(c)));
    }
}

/// Milliseconds a frame of the stack: best and median of [`REPEATS`] runs of [`FRAMES`] frames. Each frame writes
/// the window's end (the pins' pose, the skin surface and the ceiling), refits, steps and advances.
fn time_stack<T: Real>(columns: usize, rows: usize, ceiling: bool) -> (f64, f64) {
    let (mut kernel, poses, body, layer) = stack::<T>(columns, rows, ceiling);
    kernel.layers_mut()[0].prev.clone_from(&poses[0]);
    pose_surface(&body, kernel.prev_surface_mut().unwrap());
    if let (Some(layer), Some(((), out))) = (&layer, kernel.layers_mut()[0].prev_ceiling_mut()) {
        pose_surface(layer, out);
    }
    kernel.refit_prev().unwrap();
    let mut frame = 0usize;
    let mut run = |kernel: &mut Kernel<T, ()>, frames: usize| {
        let start = Instant::now();
        for _ in 0..frames {
            kernel.layers_mut()[0].next.clone_from(&poses[frame % SWAY_FRAMES + 1]);
            pose_surface(&body, kernel.next_surface_mut().unwrap());
            if let (Some(layer), Some(((), out))) = (&layer, kernel.layers_mut()[0].next_ceiling_mut()) {
                pose_surface(layer, out);
            }
            kernel.refit_next().unwrap();
            kernel.step(8).unwrap();
            kernel.advance();
            frame += 1;
        }
        start.elapsed().as_secs_f64() * 1000.0 / frames as f64
    };
    run(&mut kernel, WARMUP_FRAMES);
    let mut runs: Vec<f64> = (0..REPEATS).map(|_| run(&mut kernel, FRAMES)).collect();
    black_box(kernel.layers()[0].state.x.as_slice());
    runs.sort_by(f64::total_cmp);
    (runs[0], runs[REPEATS / 2])
}

fn main() {
    println!(
        "{} {}, release, one thread; ms per 60 Hz frame, best (median) of {REPEATS} runs of {FRAMES} frames\n",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("| particles | distance rows | bend stencils | scenario | f32 | f64 |");
    println!("|---|---|---|---|---|---|");
    for (columns, rows) in [(14, 14), (24, 16), (48, 36), (60, 60)] {
        for (scenario, label) in [
            (Scenario::Free, "no colliders"),
            (Scenario::Apart, "16 capsules apart"),
            (Scenario::Touching, "16 capsules touching"),
        ] {
            let case = build(columns, rows, scenario);
            let rig64 = Rig::new(case.arrays.clone()).unwrap();
            let (d, s) = (rig64.arrays().distance_pairs.len(), rig64.arrays().bend_ids.len());
            let rig32: Rig<f32> = rig64.cast().unwrap();
            let poses32: Vec<Pose<f32>> = case.poses.iter().map(Pose::cast).collect();
            let (b32, m32) = time(rig32, &poses32);
            let (b64, m64) = time(rig64, &case.poses);
            println!(
                "| {} ({columns} x {rows}) | {d} | {s} | {label} | {b32:.3} ({m32:.3}) | {b64:.3} ({m64:.3}) |",
                columns * rows
            );
        }
    }
    println!("\nThe stack (`Kernel`), no colliders, every backstop row picked on the skin surface:\n");
    println!("| particles | ceiling rows | f32 | f64 |");
    println!("|---|---|---|---|");
    for (columns, rows) in [(14, 14), (24, 16), (48, 36)] {
        for ceiling in [false, true] {
            let (b32, m32) = time_stack::<f32>(columns, rows, ceiling);
            let (b64, m64) = time_stack::<f64>(columns, rows, ceiling);
            let count = if ceiling { columns * (rows - 1) } else { 0 };
            println!(
                "| {} ({columns} x {rows}) | {count} | {b32:.3} ({m32:.3}) | {b64:.3} ({m64:.3}) |",
                columns * rows
            );
        }
    }
}
