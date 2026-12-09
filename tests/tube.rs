//! A short tube of cloth, kicked and left hanging, comes to rest: the step's constraint pass is symmetric
//! (`Ladvien/golem_mcp` issues 370 and 388, `dark-incorporated/bevy_drape` issue 15).
//!
//! One forward Gauss-Seidel sweep is not self-adjoint in the mass metric, so the correction it applies does work on the
//! cloth, and a stiff, damped, closed net gained energy from it: the 8 x 6 tube below, kicked at 5 cm/s, had kinetic energy
//! x74 after 400 frames, and the 16 x 6 one x178, with no collider, bend or tether in play. The pass is the colours forward
//! and then back (symmetric Gauss-Seidel: Saad, *Iterative Methods for Sparse Linear Systems*, SIAM 2003, DOI
//! 10.1137/1.9780898718003). The property itself (the pass's asymmetry, and the spectral radius of the frame map at 8 and
//! 32 substeps) is measured in `Ladvien/golem_mcp`'s `tests/test_cloth_symmetric_pass.py`, in float64 against the reference;
//! this file holds the repro, whose rig is built here: distance rows only, as #370's own probe with the bend and tethers
//! switched off found it still pumped.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy_drape::{ClothSim, Pose, Rig, RigArrays, SUBSTEP_S, State};

/// The repro's: radius, height of the top ring, ring spacing (metres); damping (1/s); the kick (m/s); frames.
const RADIUS_M: f64 = 0.07;
const TOP_M: f64 = 0.30;
const RING_SPACING_M: f64 = 0.03;
const DAMPING_PER_S: f64 = 6.0;
const KICK_MPS: [f64; 3] = [0.05, 0.02, 0.0];
const FRAMES: usize = 400;
/// `golem_blender.dressing.xpbd.material.TEST_CLOTH`: a stretch compliance of 1e-6 m/N and 0.2 kg/m^2.
const COMPLIANCE_M_PER_N: f64 = 1e-6;
const AREAL_DENSITY_KG_M2: f64 = 0.2;
/// A tether so long it never acts.
const TETHER_OFF_M: f64 = 1000.0;

/// The tube of `around` columns and `rings` rings, its top ring pinned: every edge of the triangulation (ring, vertical and
/// one diagonal a quad, as `triangulated_mesh` makes them), coloured greedily.
fn tube(around: usize, rings: usize) -> RigArrays<f64> {
    let mut rest = Vec::new();
    for j in 0..rings {
        for i in 0..around {
            let t = 2.0 * std::f64::consts::PI * i as f64 / around as f64;
            rest.push([RADIUS_M * t.cos(), RADIUS_M * t.sin(), TOP_M - j as f64 * RING_SPACING_M]);
        }
    }
    let mut edges: Vec<[u32; 2]> = Vec::new();
    for j in 0..rings - 1 {
        for i in 0..around {
            let (p, c) = (j * around + i, j * around + (i + 1) % around);
            for (a, b) in
                [(p, p + around), (p, c), (p + around, c), (p + around, c + around), (c + around, c)]
            {
                edges.push([a.min(b) as u32, a.max(b) as u32]);
            }
        }
    }
    edges.sort_unstable();
    edges.dedup();
    // Greedy colouring: a colour takes an edge while it shares no particle with one already in it.
    let mut colours: Vec<(Vec<[u32; 2]>, std::collections::HashSet<u32>)> = Vec::new();
    for e in edges {
        match colours.iter_mut().find(|(_, used)| !used.contains(&e[0]) && !used.contains(&e[1])) {
            Some((rows, used)) => {
                rows.push(e);
                used.extend(e);
            }
            None => colours.push((vec![e], e.into_iter().collect())),
        }
    }
    let mut pairs: Vec<[u32; 2]> = Vec::new();
    let mut ends = Vec::new();
    for (rows, _) in &colours {
        pairs.extend(rows);
        ends.push(pairs.len() as u32);
    }
    let length = |a: [f64; 3], b: [f64; 3]| {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    // One mass for every free particle: the tube's area share (2 pi r a ring spacing), at TEST_CLOTH's density.
    let area_each =
        2.0 * std::f64::consts::PI * RADIUS_M * RING_SPACING_M * (rings - 1) as f64 / (around * rings) as f64;
    let free: Vec<u32> = (around as u32..(around * rings) as u32).collect();
    RigArrays {
        name: "tube".into(),
        damping_per_s: DAMPING_PER_S,
        gravity_mps2: [0.0, 0.0, -9.81],
        inverse_mass: (0..around * rings)
            .map(|i| if i < around { 0.0 } else { 1.0 / (AREAL_DENSITY_KG_M2 * area_each) })
            .collect(),
        distance_rest_m: pairs.iter().map(|p| length(rest[p[0] as usize], rest[p[1] as usize])).collect(),
        distance_compliance: vec![COMPLIANCE_M_PER_N; pairs.len()],
        distance_pairs: pairs,
        distance_colour_ends: ends,
        bend_ids: vec![],
        bend_k: vec![],
        bend_rest_m: vec![],
        bend_compliance: vec![],
        bend_colour_ends: vec![],
        tether_anchor: free.iter().map(|&i| i % around as u32).collect(),
        tether_length_m: vec![TETHER_OFF_M; free.len()],
        tether_particle: free,
        max_distance_particle: vec![],
        max_distance_m: vec![],
        backstop_particle: vec![],
        backstop_offset_m: vec![],
        ceiling_particle: vec![],
        ceiling_standoff_m: vec![],
        capsule_radius_a_m: vec![],
        capsule_radius_b_m: vec![],
        sphere_radius_m: vec![],
        rest,
    }
}

/// Kinetic energy after the last frame over after the first, the tube kicked and stepped at the identity pose.
fn kinetic_energy_ratio(around: usize, rings: usize) -> f64 {
    let rig = Rig::new(tube(around, rings)).unwrap();
    let mut pose = Pose::zeros(&rig);
    pose.target = rig.arrays().rest.clone();
    let mass: Vec<f64> =
        rig.arrays().inverse_mass.iter().map(|&w| if w > 0.0 { 1.0 / w } else { 0.0 }).collect();
    let mut state = State::at_rest(&rig);
    for (v, &m) in state.v.iter_mut().zip(&mass) {
        if m > 0.0 {
            *v = KICK_MPS;
        }
    }
    let mut sim = ClothSim::new(rig);
    let energy = |state: &State<f64>| {
        0.5 * state
            .v
            .iter()
            .zip(&mass)
            .map(|(v, m)| m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
            .sum::<f64>()
    };
    let mut first = 0.0;
    for frame in 0..FRAMES {
        sim.step_frame(&mut state, &pose, &pose).unwrap();
        if frame == 0 {
            first = energy(&state);
        }
    }
    energy(&state) / first
}

#[test]
fn a_kicked_hanging_tube_loses_energy() {
    assert_eq!(SUBSTEP_S, 1.0 / 480.0);
    for (around, rings) in [(8, 6), (16, 6)] {
        let ratio = kinetic_energy_ratio(around, rings);
        assert!(ratio < 1.0, "{around} x {rings} tube: kinetic energy x{ratio:.3e} in {FRAMES} frames");
    }
}
