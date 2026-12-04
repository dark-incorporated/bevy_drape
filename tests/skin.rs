//! The pose layer on the fixture's cape: the skinning of the pins, the backstop and the colliders, and the stack that
//! steps a cape over a skirt.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::gltf::gltf::Gltf;
use bevy_drape::skin::{Skinning, pose_layer};
use bevy_drape::{ClothStack, Pose, Rig};
use common::*;

fn fixture(name: &str) -> bevy_drape::export::ClothFile {
    let bytes = std::fs::read(fixtures().join(name)).unwrap();
    bevy_drape::export::read(&Gltf::from_slice_without_validation(&bytes).unwrap()).unwrap().unwrap()
}

const JOINTS: usize = 22;
const IDENTITY: Skinning = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// A quarter turn about +y then a move: `p -> (z, y, -x) + t`.
fn quarter_turn(t: [f32; 3]) -> Skinning {
    [[0.0, 0.0, 1.0, t[0]], [0.0, 1.0, 0.0, t[1]], [-1.0, 0.0, 0.0, t[2]]]
}

fn near(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

#[test]
fn the_rest_pose_leaves_everything_where_it_was() {
    let cloth = fixture("cape.glb").cloths.remove(0);
    let rig = Rig::new(cloth.rig.clone()).unwrap();
    let mut pose = Pose::zeros(&rig);
    pose_layer(&cloth, &rig.arrays().rest, &[IDENTITY; JOINTS], &mut pose).unwrap();
    // Skin weights sum to 1 to a few ulps: the blend of identity matrices is the point.
    for (target, rest) in pose.target.iter().zip(&rig.arrays().rest) {
        assert!(near(*target, *rest, 1.0e-6), "{target:?} vs {rest:?}");
    }
    let b = cloth.backstop.as_ref().unwrap();
    for (p, q) in pose.backstop_position.iter().zip(&b.position) {
        assert!(near(*p, *q, 1.0e-6));
    }
    for n in &pose.backstop_normal {
        assert!(
            ((n[0] * n[0] + n[1] * n[1]) + n[2] * n[2] - 1.0).abs() < 1.0e-6,
            "a backstop normal is unit"
        );
    }
    assert!(!cloth.capsules.is_empty());
    for (i, c) in cloth.capsules.iter().enumerate() {
        assert_eq!(
            (pose.capsule_a[i], pose.capsule_b[i]),
            (c.a, c.b),
            "a capsule's ends are exact at the identity"
        );
    }
}

#[test]
fn a_rigid_motion_of_every_joint_moves_every_output_the_same_way() {
    let cloth = fixture("cape.glb").cloths.remove(0);
    let rig = Rig::new(cloth.rig.clone()).unwrap();
    let t = [0.5, -0.25, 2.0];
    let m = quarter_turn(t);
    let mut pose = Pose::zeros(&rig);
    pose_layer(&cloth, &rig.arrays().rest, &[m; JOINTS], &mut pose).unwrap();
    let moved = |p: [f32; 3]| [p[2] + t[0], p[1] + t[1], -p[0] + t[2]];
    for (target, rest) in pose.target.iter().zip(&rig.arrays().rest) {
        assert!(near(*target, moved(*rest), 1.0e-5));
    }
    let b = cloth.backstop.as_ref().unwrap();
    for (i, (p, n)) in b.position.iter().zip(&b.normal).enumerate() {
        assert!(near(pose.backstop_position[i], moved(*p), 1.0e-5));
        // A direction turns and does not move.
        assert!(near(pose.backstop_normal[i], [n[2], n[1], -n[0]], 1.0e-5));
    }
    for (i, c) in cloth.capsules.iter().enumerate() {
        assert!(near(pose.capsule_a[i], moved(c.a), 1.0e-5) && near(pose.capsule_b[i], moved(c.b), 1.0e-5));
    }
}

#[test]
fn matrices_that_do_not_make_a_pose_are_refused() {
    let cloth = fixture("cape.glb").cloths.remove(0);
    let rig = Rig::new(cloth.rig.clone()).unwrap();
    let mut pose = Pose::zeros(&rig);
    let mut mats = [IDENTITY; JOINTS];
    mats[3][1][1] = f32::NAN;
    assert!(pose_layer(&cloth, &rig.arrays().rest, &mats, &mut pose).is_err());
}

#[test]
fn a_stack_steps_the_same_bits_every_time() {
    let file = fixture("skirt_cape.glb");
    let mats = [IDENTITY; JOINTS];
    let run = || {
        let mut stack = ClothStack::new(file.cloths.clone()).unwrap();
        let both: [&[Skinning]; 2] = [&mats, &mats];
        stack.place(&both, &[JOINTS, JOINTS]).unwrap();
        for _ in 0..30 {
            stack.step(&both, &[JOINTS, JOINTS], 8).unwrap();
        }
        stack.layers().iter().map(|l| l.state.x.clone()).collect::<Vec<_>>()
    };
    let (a, b) = (run(), run());
    assert_eq!(a, b);
    assert!(a.iter().flatten().flatten().all(|v| v.is_finite()));
}

/// How many of the cape's rows that read the skirt have the cape's particle behind the skirt triangle they read,
/// after a second with the skirt's skin moved 3 cm along x and the cape's left where it was (`read_the_skirt`: the
/// cape's rows keep reading the skirt; else they are cut and the cape keeps the surface its own skin gave it).
fn behind_the_skirt(read_the_skirt: bool) -> (usize, usize) {
    let file = fixture("skirt_cape.glb");
    let still = [IDENTITY; JOINTS];
    let mut moved = still;
    moved.iter_mut().for_each(|m| m[0][3] = 0.03);
    let mut cloths = file.cloths.clone();
    if !read_the_skirt {
        cloths[1].sim_rows.clear();
    }
    let mut stack = ClothStack::new(cloths).unwrap();
    let both: [&[Skinning]; 2] = [&moved, &still];
    stack.place(&both, &[JOINTS, JOINTS]).unwrap();
    for _ in 0..60 {
        stack.step(&both, &[JOINTS, JOINTS], 8).unwrap();
    }
    let (skirt, cape) = (&stack.layers()[0], &stack.layers()[1]);
    let mut behind = 0;
    for row in &file.cloths[1].sim_rows {
        let [a, b, c] = skirt.cloth.triangles[row.triangle as usize].map(|i| skirt.state.x[i as usize]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let particle = cape.cloth.rig.backstop_particle[row.row as usize] as usize;
        let d = cape.state.x[particle];
        if (d[0] - a[0]) * n[0] + (d[1] - a[1]) * n[1] + (d[2] - a[2]) * n[2] < 0.0 {
            behind += 1;
        }
    }
    (behind, file.cloths[1].sim_rows.len())
}

#[test]
fn a_cape_over_a_moving_skirt_is_held_outside_it_only_by_reading_it() {
    let (with, rows) = behind_the_skirt(true);
    let (without, _) = behind_the_skirt(false);
    assert_eq!(with, 0, "reading the skirt keeps all {rows} of the rows' particles outside it");
    assert!(without > 0, "the check is only a check if cutting the rows lets the cape into the skirt");
}
