//! Replays the golden files written by `scripts/write_cloth_golden.py` in `Ladvien/golem_mcp`: the reference step
//! in Python (64-bit) against this crate's step, in 64-bit (bit for bit) and in 32-bit (within a tolerance).
//!
//! The files are copies of `tests/data/cloth_golden/*.json` at `Ladvien/golem_mcp`, branch `feat/outer-ceiling`
//! (issue #327 on top of #241's tapered capsules, format `cloth-golden-4`), whose `README.md` there is the format's specification. The test
//! `the_golden_files_are_the_bytes_the_reference_wrote` pins each copy to the sha256 the writer printed and the
//! reference's own test holds, so a copy that drifts from its source fails by name. A frame runs from the file's
//! `start_poses[f]` to its `end_poses[f]`: a skin row's plane is picked every frame from the particles, so the
//! start of a frame is not the end of the last (`tests/pick.rs` replays the pick itself).
//!
//! # The stack
//!
//! Format 3 carries the surfaces the planes were made on (`posed_surfaces`: the skin surface and the ceiling's at every
//! instant), so the stack kernel (`kernel::Kernel`) replays each file whole: it picks every skin and ceiling row,
//! shares the room between the two where the pinch rule says (`kernel::pinch_share`), makes the planes and steps, and
//! each frame's poses and positions must equal the reference's bit for bit.
//!
//! # `f64`: 0.0
//!
//! Both steps are IEEE 754 binary64 with only `+ - * /` and `sqrt`, in the same order, so every position after
//! every frame, and the final velocities, must be equal bit for bit. There is no tolerance.
//!
//! # `f32`: chosen before the first run
//!
//! The tolerances below were written down before this file first ran and are never tuned afterwards; each case
//! prints the deviation it measured (`cargo nextest run --no-capture`), over the whole run and in each window.
//!
//! *What is compared.* The files carry `f64` inputs and `f64` expected values only. The `f32` run gets the rig,
//! the poses and the initial state rounded once to `f32` (as the evaluator's export does), and its positions are
//! compared with the `f64` expected values. The transient is **not** compared to a fixed tolerance: the plan
//! (section 5.4, measured) found `f32` and `f64` 9.9 mm apart at frame 60 on a 196-particle cloth with sixteen
//! capsules, and 0.07 mm apart at rest, because a particle on either side of a collider's surface takes a
//! different branch. So two windows are compared, and the rest is only printed:
//!
//! * the first [`EARLY_FRAMES`] frames (the first 10, before branches can have diverged much), and
//! * the last [`SETTLED_FRAMES`] frames, where the cloth is at rest: in the files' last frame the fastest particle
//!   moves 2.2e-5 m, 4.5e-6 m and 9.8e-6 m (measured in PR A; capsule_push's taper in golem_mcp issue 241).
//!
//! *`F32_SETTLED_TOL_M` = 1e-4 m.* A step does about 60 floating point operations a particle on values up to
//! 0.6 m. A binary32 value rounds with a relative error of at most 2^-24 = 6e-8, so one operation errs by
//! at most 3.6e-8 m. The cloth is damped (6 a second in the files, 0.9875 a substep), so what was rounded long ago
//! has decayed: the error at rest is about what 80 substeps of random rounding leave, sqrt(80 * 60) * 3.6e-8 =
//! 2.5e-6 m, and the plan measured 7e-5 m between the two precisions at rest on a harder cloth. The tolerance is
//! 1e-4 m: 40 times the random estimate, and above the plan's measurement. A wrong constant, a wrong operation
//! order or a wrong branch is millimetres: the files' own features move the trajectory by 3.5 to 13 mm (tethers),
//! 46 mm (capsule), 131 mm (sphere), 297 mm (max distance) and 70 mm (backstop), measured in PR A.
//!
//! *`F32_EARLY_TOL_M` = 5e-4 m.* Over the first 10 frames (80 substeps) the same rounding, undamped by time and
//! added in the worst case instead of at random, is 80 * 60 * 3.6e-8 = 1.7e-4 m. The tolerance is three times that.
//!
//! *The contacts.* In both windows, on every frame, the same colliders push: the `f32` run and the `f64` run
//! must agree on which capsules and spheres moved a particle, and on whether a tether, a max-distance sphere or a
//! backstop did. A different set is a different branch, not a rounding error. (The counts of pushes are printed,
//! not compared: a particle resting on a surface flips by one with rounding.)

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy_drape::kernel::{CeilingInput, ClothInput, Kernel, SkinRows, SurfaceInput};
use bevy_drape::{ClothSim, FrameReport, Pose, Rig, RigArrays, SUBSTEP_S, SUBSTEPS_PER_FRAME, State};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// The files' names and the sha256 `scripts/write_cloth_golden.py` printed for them (golem_mcp issue #327: format 4
/// added the posed surfaces and the ceiling arrays to format 3, which gave a capsule a radius at each end (issue
/// #241); the first three's expected positions are format 3's, and the ceiling's #327's before the taper, bit for
/// bit). The ceiling's case is a flat patch between a body plane and a V-shaped plate, not the tube in a
/// swinging cuff that golem's own ceiling test uses: the step gains energy on short hanging tubes
/// (`dark-incorporated/bevy_drape` issue 15, `Ladvien/golem_mcp` issue 370), a defect of its own that a golden must
/// not pin.
const GOLDENS: [(&str, &str); 4] = [
    ("hanging_swing", "99dd3f0c6596e7b599fb88496812fa1decc29c6690b0768fa5ece0051baf66ae"),
    ("capsule_push", "061b4a448dbd7d524a3c1535e5a74ce69531050fce1164e6cf09bb4985693777"),
    ("tether_max_distance_backstop", "b311800d99040d9fa825b675eba5420ec4ca63bd96640103d4a405e4c15a0b72"),
    ("ceiling_groove", "e45de9fb6014bba56856e1d27aab94a3a5f1f6360d0db3f44a0201a376ddcbff"),
];

/// The most a particle's position may differ from the reference in the last [`SETTLED_FRAMES`] frames, in metres.
const F32_SETTLED_TOL_M: f64 = 1.0e-4;
/// The most a particle's position may differ from the reference in the first [`EARLY_FRAMES`] frames, in metres.
const F32_EARLY_TOL_M: f64 = 5.0e-4;
/// The frames at the start that are compared.
const EARLY_FRAMES: usize = 10;
/// The frames at the end that are compared.
const SETTLED_FRAMES: usize = 60;

fn path(name: &str) -> String {
    format!("{}/tests/golden/{name}.json", env!("CARGO_MANIFEST_DIR"))
}

// ---- reading -----------------------------------------------------------------------------------------------

fn shape(v: &Value) -> Vec<usize> {
    v["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect()
}

/// A `{"shape", "hex_f64"}` array: 16 hex digits a value, each the big-endian bit pattern.
fn floats(v: &Value) -> (Vec<usize>, Vec<f64>) {
    let shape = shape(v);
    let hex = v["hex_f64"].as_str().unwrap();
    assert_eq!(hex.len(), 16 * shape.iter().product::<usize>(), "hex_f64 length against shape {shape:?}");
    let values = (0..hex.len() / 16)
        .map(|i| f64::from_bits(u64::from_str_radix(&hex[16 * i..16 * i + 16], 16).unwrap()))
        .collect();
    (shape, values)
}

fn scalar(v: &Value) -> f64 {
    let (shape, values) = floats(v);
    assert!(shape.is_empty());
    values[0]
}

fn vector(v: &Value) -> Vec<f64> {
    floats(v).1
}

fn rows<const W: usize>(v: &Value) -> Vec<[f64; W]> {
    let (shape, values) = floats(v);
    assert_eq!(shape.last(), Some(&W), "rows of {W}");
    values.chunks(W).map(|c| <[f64; W]>::try_from(c).unwrap()).collect()
}

fn ints(v: &Value) -> Vec<u32> {
    v["u32"].as_array().unwrap().iter().map(|n| u32::try_from(n.as_u64().unwrap()).unwrap()).collect()
}

fn int_rows<const W: usize>(v: &Value) -> Vec<[u32; W]> {
    ints(v).chunks(W).map(|c| <[u32; W]>::try_from(c).unwrap()).collect()
}

/// A surface: its triangles, its rest vertices and its posed vertices at each instant.
type Surface = (Vec<[u32; 3]>, Vec<[f32; 3]>, Vec<Vec<[f64; 3]>>);

struct Golden {
    rig: Rig<f64>,
    /// The skin surface (its triangles and rest vertices) and each instant's posed vertices, `frames + 1`.
    skin: Surface,
    /// The ceiling's surface, likewise.
    ceiling: Surface,
    /// The skin rows: each one's backstop row and standoff.
    skin_rows: (Vec<u32>, Vec<f64>),
    /// The pose at the start of each frame, and at its end.
    starts: Vec<Pose<f64>>,
    ends: Vec<Pose<f64>>,
    initial: State<f64>,
    expected_x: Vec<Vec<[f64; 3]>>,
    expected_v_final: Vec<[f64; 3]>,
}

fn load(name: &str) -> Golden {
    let text = std::fs::read_to_string(path(name)).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(doc["format"], "cloth-golden-4");
    assert_eq!(doc["case"], name);
    let constants = &doc["constants"];
    assert_eq!(constants["substeps_per_frame"].as_u64(), Some(SUBSTEPS_PER_FRAME as u64));
    assert_eq!(scalar(&constants["substep_s"]).to_bits(), SUBSTEP_S.to_bits());

    let r = &doc["rig"]["arrays"];
    let gravity = vector(&r["gravity_mps2"]);
    let rig = Rig::new(RigArrays {
        name: doc["rig"]["name"].as_str().unwrap().to_string(),
        damping_per_s: scalar(&doc["rig"]["damping_per_s"]),
        gravity_mps2: [gravity[0], gravity[1], gravity[2]],
        rest: rows(&r["rest"]),
        inverse_mass: vector(&r["inverse_mass"]),
        distance_pairs: int_rows(&r["distance_pairs"]),
        distance_rest_m: vector(&r["distance_rest_m"]),
        distance_compliance: vector(&r["distance_compliance"]),
        distance_colour_ends: ints(&r["distance_colour_ends"]),
        bend_ids: int_rows(&r["bend_ids"]),
        bend_k: rows(&r["bend_k"]),
        bend_rest_m: rows(&r["bend_rest_m"]),
        bend_compliance: vector(&r["bend_compliance"]),
        bend_colour_ends: ints(&r["bend_colour_ends"]),
        tether_particle: ints(&r["tether_particle"]),
        tether_anchor: ints(&r["tether_anchor"]),
        tether_length_m: vector(&r["tether_length_m"]),
        max_distance_particle: ints(&r["max_distance_particle"]),
        max_distance_m: vector(&r["max_distance_m"]),
        backstop_particle: ints(&r["backstop_particle"]),
        backstop_offset_m: vector(&r["backstop_offset_m"]),
        ceiling_particle: ints(&r["ceiling_particle"]),
        ceiling_standoff_m: vector(&r["ceiling_standoff_m"]),
        capsule_radius_a_m: vector(&r["capsule_radius_a_m"]),
        capsule_radius_b_m: vector(&r["capsule_radius_b_m"]),
        sphere_radius_m: vector(&r["sphere_radius_m"]),
    })
    .unwrap();

    // `start_poses.*` and `end_poses.*` are (frames, rows, 3): cut one array into the frames' rows.
    let poses_of = |which: &str| -> Vec<Pose<f64>> {
        let per_frame = |key: &str, rows_per_frame: usize| -> Vec<Vec<[f64; 3]>> {
            let all: Vec<[f64; 3]> = rows(&doc[which][key]);
            if rows_per_frame == 0 {
                return vec![Vec::new(); shape(&doc[which][key])[0]];
            }
            all.chunks(rows_per_frame).map(<[_]>::to_vec).collect()
        };
        let a = rig.arrays();
        let (target, bp, bn) = (
            per_frame("target", a.rest.len()),
            per_frame("backstop_position", a.backstop_particle.len()),
            per_frame("backstop_normal", a.backstop_particle.len()),
        );
        let (ca, cb, sc) = (
            per_frame("capsule_a", a.capsule_radius_a_m.len()),
            per_frame("capsule_b", a.capsule_radius_a_m.len()),
            per_frame("sphere_centre", a.sphere_radius_m.len()),
        );
        let (cp, cn) = (
            per_frame("ceiling_position", a.ceiling_particle.len()),
            per_frame("ceiling_normal", a.ceiling_particle.len()),
        );
        let poses = (0..target.len())
            .map(|f| Pose {
                target: target[f].clone(),
                backstop_position: bp[f].clone(),
                backstop_normal: bn[f].clone(),
                capsule_a: ca[f].clone(),
                capsule_b: cb[f].clone(),
                sphere_centre: sc[f].clone(),
                ceiling_position: cp[f].clone(),
                ceiling_normal: cn[f].clone(),
            })
            .collect::<Vec<_>>();
        for pose in &poses {
            pose.fits(&rig).unwrap();
        }
        poses
    };
    let (starts, ends) = (poses_of("start_poses"), poses_of("end_poses"));
    let a = rig.arrays();

    let initial = State { x: rows(&doc["initial"]["x"]), v: rows(&doc["initial"]["v"]) };
    let frames = shape(&doc["expected"]["x"])[0];
    assert_eq!((starts.len(), ends.len()), (frames, frames));
    let n = a.rest.len();
    let expected_x = rows::<3>(&doc["expected"]["x"]).chunks(n).map(<[_]>::to_vec).collect();
    let surface = |prefix: &str, posed: &str| {
        let rest: Vec<[f64; 3]> = rows(&r[format!("{prefix}_position")]);
        let instants = shape(&doc["posed_surfaces"][posed])[0];
        let all: Vec<[f64; 3]> = rows(&doc["posed_surfaces"][posed]);
        let at = if rest.is_empty() {
            vec![Vec::new(); instants]
        } else {
            all.chunks(rest.len()).map(<[_]>::to_vec).collect()
        };
        assert_eq!(at.len(), frames + 1, "{posed}: an instant a frame, and the last frame's end");
        (int_rows(&r[format!("{prefix}_triangle")]), rest.iter().map(|p| p.map(|c| c as f32)).collect(), at)
    };
    Golden {
        skin: surface("backstop_surface", "backstop_surface"),
        ceiling: surface("ceiling_surface", "ceiling_surface"),
        skin_rows: (ints(&r["backstop_skin_row"]), vector(&r["backstop_skin_standoff_m"])),
        rig,
        starts,
        ends,
        initial,
        expected_x,
        expected_v_final: rows(&doc["expected"]["v_final"]),
    }
}

/// The reference's pick constants (`surface.PICK_BAND_M`, `surface.VERTEX_NORMAL_MIN_M2`), as the pick goldens carry
/// them: the step goldens do not.
fn pick_constants() -> (f64, f64) {
    let text = std::fs::read_to_string(path("pick_groove")).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    (scalar(&doc["constants"]["pick_band_m"]), scalar(&doc["constants"]["vertex_normal_min_m2"]))
}

fn pushed(r: &FrameReport) -> (Vec<bool>, Vec<bool>, [bool; 3]) {
    (
        r.capsule_pushes.iter().map(|&n| n > 0).collect(),
        r.sphere_pushes.iter().map(|&n| n > 0).collect(),
        [r.tether_pulls > 0, r.max_distance_pulls > 0, r.backstop_pushes > 0],
    )
}

// ---- tests -------------------------------------------------------------------------------------------------

#[test]
fn the_golden_files_are_the_bytes_the_reference_wrote() {
    for (name, sha256) in GOLDENS {
        let bytes = std::fs::read(path(name)).unwrap();
        let hex: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex, sha256,
            "tests/golden/{name}.json is not the file Ladvien/golem_mcp wrote (spec 4.3, cloth-golden-4: issue 327's branch feat/outer-ceiling over issue 241's tapered capsules)"
        );
    }
}

#[test]
fn f64_replays_every_golden_bit_for_bit() {
    for (name, _) in GOLDENS {
        let g = load(name);
        let mut sim = ClothSim::new(g.rig.clone());
        let mut state = g.initial.clone();
        let frames = g.expected_x.len();
        for f in 0..frames {
            sim.step_frame(&mut state, &g.starts[f], &g.ends[f]).unwrap();
            for (i, (got, want)) in state.x.iter().zip(&g.expected_x[f]).enumerate() {
                for k in 0..3 {
                    assert_eq!(
                        got[k].to_bits(),
                        want[k].to_bits(),
                        "{name}: frame {f}, particle {i}, axis {k}: {:e} against the reference's {:e}",
                        got[k],
                        want[k]
                    );
                }
            }
        }
        for (i, (got, want)) in state.v.iter().zip(&g.expected_v_final).enumerate() {
            for k in 0..3 {
                assert_eq!(
                    got[k].to_bits(),
                    want[k].to_bits(),
                    "{name}: final velocity of particle {i}, axis {k}"
                );
            }
        }
        println!("{name}: {frames} frames, every position and the final velocities equal bit for bit");
    }
}

#[test]
fn f32_stays_within_its_tolerance_in_the_early_and_settled_windows_and_the_same_colliders_push() {
    for (name, _) in GOLDENS {
        let g = load(name);
        let frames = g.expected_x.len();
        assert!(frames > EARLY_FRAMES + SETTLED_FRAMES);

        let mut sim64 = ClothSim::new(g.rig.clone());
        let mut state64 = g.initial.clone();
        let mut sim32 = ClothSim::new(g.rig.cast::<f32>().unwrap());
        let starts32: Vec<Pose<f32>> = g.starts.iter().map(Pose::cast).collect();
        let ends32: Vec<Pose<f32>> = g.ends.iter().map(Pose::cast).collect();
        let mut state32 = State {
            x: g.initial.x.iter().map(|r| r.map(|c| c as f32)).collect::<Vec<_>>(),
            v: g.initial.v.iter().map(|r| r.map(|c| c as f32)).collect::<Vec<_>>(),
        };

        let (mut worst_all, mut worst_early, mut worst_settled) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut worst_frame = 0;
        let mut counts = (0u64, 0u64);
        for f in 0..frames {
            let r64 = sim64.step_frame(&mut state64, &g.starts[f], &g.ends[f]).unwrap().clone();
            let r32 = sim32.step_frame(&mut state32, &starts32[f], &ends32[f]).unwrap().clone();
            let deviation = state32
                .x
                .iter()
                .zip(&g.expected_x[f])
                .flat_map(|(a, b)| (0..3).map(move |k| (f64::from(a[k]) - b[k]).abs()))
                .fold(0.0, f64::max);
            if deviation > worst_all {
                (worst_all, worst_frame) = (deviation, f);
            }
            let early = f < EARLY_FRAMES;
            let settled = f >= frames - SETTLED_FRAMES;
            if early {
                worst_early = worst_early.max(deviation);
            }
            if settled {
                worst_settled = worst_settled.max(deviation);
            }
            if early || settled {
                assert_eq!(
                    pushed(&r32),
                    pushed(&r64),
                    "{name}: frame {f}: a different set of colliders pushed in f32 and f64"
                );
                counts.0 += u64::from(r64.capsule_pushes.iter().chain(&r64.sphere_pushes).sum::<u32>());
                counts.1 += u64::from(r32.capsule_pushes.iter().chain(&r32.sphere_pushes).sum::<u32>());
            }
        }
        println!(
            "{name}: f32 against the reference: worst {:.3e} m (at frame {worst_frame}), first {EARLY_FRAMES} frames \
             {worst_early:.3e} m, last {SETTLED_FRAMES} frames {worst_settled:.3e} m; collider pushes in the windows: f64 {} f32 {}",
            worst_all, counts.0, counts.1
        );
        assert!(
            worst_early <= F32_EARLY_TOL_M,
            "{name}: first {EARLY_FRAMES} frames: {worst_early:e} m > {F32_EARLY_TOL_M:e} m"
        );
        assert!(
            worst_settled <= F32_SETTLED_TOL_M,
            "{name}: last {SETTLED_FRAMES} frames: {worst_settled:e} m > {F32_SETTLED_TOL_M:e} m"
        );
    }
}

#[test]
fn every_golden_exercises_the_features_it_claims() {
    // The replays above would pass for a step that ignored a constraint the golden never reaches. Each file's
    // reference run must have used what the file is for: collisions and limits pushed, not just present.
    let reports = |name: &str| {
        let g = load(name);
        let mut sim = ClothSim::new(g.rig.clone());
        let mut state = g.initial.clone();
        let mut total = FrameReport {
            capsule_pushes: vec![0; g.rig.arrays().capsule_radius_a_m.len()],
            sphere_pushes: vec![0; g.rig.arrays().sphere_radius_m.len()],
            ..FrameReport::default()
        };
        for f in 0..g.expected_x.len() {
            let r = sim.step_frame(&mut state, &g.starts[f], &g.ends[f]).unwrap();
            total.tether_pulls += r.tether_pulls;
            total.max_distance_pulls += r.max_distance_pulls;
            total.backstop_pushes += r.backstop_pushes;
            total.ceiling_pushes += r.ceiling_pushes;
            for (t, n) in total.capsule_pushes.iter_mut().zip(&r.capsule_pushes) {
                *t += n;
            }
            for (t, n) in total.sphere_pushes.iter_mut().zip(&r.sphere_pushes) {
                *t += n;
            }
        }
        total
    };
    let hanging = reports("hanging_swing");
    assert!(hanging.tether_pulls > 0, "hanging_swing: no tether ever pulled");
    let capsule = reports("capsule_push");
    assert!(capsule.capsule_pushes.iter().all(|&n| n > 0), "capsule_push: a capsule never pushed");
    assert!(capsule.sphere_pushes.iter().all(|&n| n > 0), "capsule_push: a sphere never pushed");
    let limits = reports("tether_max_distance_backstop");
    assert!(limits.tether_pulls > 0, "no tether pulled");
    assert!(limits.max_distance_pulls > 0, "no max-distance sphere pulled");
    assert!(limits.backstop_pushes > 0, "no backstop pushed");
    let ceiling = reports("ceiling_groove");
    assert!(ceiling.backstop_pushes > 0, "ceiling_groove: no backstop pushed");
    assert!(ceiling.ceiling_pushes > 0, "ceiling_groove: no ceiling pushed");
}

#[test]
fn the_stack_kernel_replays_every_golden_from_its_posed_surfaces_bit_for_bit() {
    let (pick_band, normal_area_min) = pick_constants();
    for (name, _) in GOLDENS {
        let g = load(name);
        let a = g.rig.arrays();
        let skin_rows = (!g.skin_rows.0.is_empty()).then(|| SkinRows {
            surface_triangles: g.skin.0.len() as u32,
            rows: g.skin_rows.0.clone(),
            standoff: g.skin_rows.1.clone(),
        });
        let ceiling = (!a.ceiling_particle.is_empty()).then(|| CeilingInput {
            triangles: g.ceiling.0.clone(),
            rest: g.ceiling.1.clone(),
            pick_band,
            normal_area_min,
        });
        let surface = skin_rows.is_some().then(|| SurfaceInput {
            triangles: g.skin.0.clone(),
            rest: g.skin.1.clone(),
            pick_band,
            normal_area_min,
        });
        let input = ClothInput {
            name: name.to_owned(),
            cloth: (),
            rig: a.clone(),
            triangles: Vec::new(),
            skin_rows,
            sim_rows: Vec::new(),
            ceiling,
        };
        let mut kernel: Kernel<f64, ()> = Kernel::new(vec![input], surface).unwrap();
        kernel.layers_mut()[0].state = g.initial.clone();
        let (mut pinched, mut no_room) = (0, 0);
        for f in 0..g.expected_x.len() {
            if let Some(out) = kernel.prev_surface_mut() {
                out.copy_from_slice(&g.skin.2[f]);
            }
            if let Some(out) = kernel.next_surface_mut() {
                out.copy_from_slice(&g.skin.2[f + 1]);
            }
            let layer = &mut kernel.layers_mut()[0];
            if let Some(((), out)) = layer.prev_ceiling_mut() {
                out.copy_from_slice(&g.ceiling.2[f]);
            }
            if let Some(((), out)) = layer.next_ceiling_mut() {
                out.copy_from_slice(&g.ceiling.2[f + 1]);
            }
            layer.prev.clone_from(&g.starts[f]);
            layer.next.clone_from(&g.ends[f]);
            kernel.refit_prev().unwrap();
            kernel.refit_next().unwrap();
            kernel.step(SUBSTEPS_PER_FRAME).unwrap();
            let layer = &kernel.layers()[0];
            let report = layer.ceiling_report();
            pinched += report.pinched;
            no_room += report.no_room;
            for (which, got, want) in
                [("start", layer.window().0, &g.starts[f]), ("end", layer.window().1, &g.ends[f])]
            {
                for (field, got, want) in [
                    ("backstop_position", &got.backstop_position, &want.backstop_position),
                    ("backstop_normal", &got.backstop_normal, &want.backstop_normal),
                    ("ceiling_position", &got.ceiling_position, &want.ceiling_position),
                    ("ceiling_normal", &got.ceiling_normal, &want.ceiling_normal),
                ] {
                    for (row, (g, w)) in got.iter().zip(want).enumerate() {
                        assert_eq!(
                            g.map(f64::to_bits),
                            w.map(f64::to_bits),
                            "{name}: frame {f}, {which} pose, {field} row {row}: {g:?} against the reference's {w:?}"
                        );
                    }
                }
            }
            for (i, (got, want)) in layer.state.x.iter().zip(&g.expected_x[f]).enumerate() {
                assert_eq!(
                    got.map(f64::to_bits),
                    want.map(f64::to_bits),
                    "{name}: frame {f}, particle {i}: {got:?} against the reference's {want:?}"
                );
            }
        }
        println!(
            "{name}: the stack made every plane and position bit for bit; {pinched} rows pinched, {no_room} with no room"
        );
        if name == "ceiling_groove" {
            // As the reference's own test has it (golem_mcp `test_the_ceiling_golden_pinches_and_pushes_against_the_plate`).
            assert!(pinched > 0 && no_room == 0, "{name}: {pinched} rows pinched, {no_room} with no room");
        }
    }
}
