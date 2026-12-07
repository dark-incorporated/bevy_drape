//! The plugin on a real `App`: a dressed GLB that `golem_mcp` wrote is loaded through Bevy's glTF hook, spawned as a
//! scene, moved by a system that sways the character, and the garment bones the plugin drives are checked against
//! the cloth's own state, through the matrices Bevy's skinning draws the garment with (each joint's `GlobalTransform`
//! times its inverse bind matrix, after transform propagation).

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::app::App;
use bevy::asset::Assets;
use bevy::ecs::hierarchy::Children;
use bevy::ecs::prelude::{Entity, With};
use bevy::math::{Mat4, Vec3};
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::mesh::{Mesh, Mesh3d, VertexAttributeValues};
use bevy::transform::components::{GlobalTransform, Transform};
use bevy::world_serialization::WorldAssetRoot;
use bevy_drape::{ClothCharacter, ClothNode, ClothRejected, ClothRuntime, ClothTimestep};
use common::*;

/// How far a bone's skinning matrix may put its bind position from its particle, in the file's units: `f32` rounding
/// of a transform propagated down a skeleton of a dozen joints, about 1e-7 a step. Chosen: the parity limit of
/// golem_mcp #279, 1e-5.
const BONE_TOL: f32 = 1.0e-5;
/// How far a bone's rotation may be from orthonormal, per entry of `R R^T - I`.
const ORTHONORMAL_TOL: f32 = 1.0e-5;
/// The garment bones' budget (golem_mcp `docs/plans/garment-bones.md`, measured with the whole stencil): a vertex
/// drawn by the skin is within 4 mm of where the reference solver puts it at the 95th percentile and 15 mm at worst.
/// The fixtures' units are metres.
const SKIN_P95_TOL: f32 = 4.0e-3;
const SKIN_WORST_TOL: f32 = 15.0e-3;
/// The cloth must have moved at least this far against the garment's rest, in the file's units, for a check of where
/// it is drawn to prove anything.
const MIN_MOVE: f32 = 1.0e-3;

/// The scene roots that hold a runtime.
fn roots(app: &mut App) -> Vec<Entity> {
    app.world_mut().query_filtered::<Entity, With<ClothRuntime>>().iter(app.world()).collect()
}

/// Moves the scene's top entity `top` along x for `frames` frames, and returns the offset it ends at.
fn sway(app: &mut App, top: Entity, frames: u32) -> Vec3 {
    let mut offset = Vec3::ZERO;
    for frame in 0..frames {
        offset = Vec3::new(0.3 * (frame as f32 * 0.07).sin(), 0.0, 0.0);
        app.world_mut().get_mut::<Transform>(top).unwrap().translation = offset;
        app.update();
    }
    offset
}

fn tops(app: &mut App) -> Vec<Entity> {
    app.world_mut().query_filtered::<Entity, With<WorldAssetRoot>>().iter(app.world()).collect()
}

/// The skinned mesh entity of cloth `cloth` under the scene root `root`.
fn garment(app: &App, root: Entity, cloth: usize) -> Entity {
    let world = app.world();
    let mut stack = vec![root];
    let mut node = None;
    while let Some(e) = stack.pop() {
        if world.get::<ClothNode>(e).is_some_and(|n| n.0 == cloth) {
            node = Some(e);
            break;
        }
        stack.extend(world.get::<Children>(e).into_iter().flat_map(|c| c.iter()));
    }
    let mut stack = vec![node.expect("the cloth's node")];
    while let Some(e) = stack.pop() {
        if world.get::<SkinnedMesh>(e).is_some() {
            return e;
        }
        stack.extend(world.get::<Children>(e).into_iter().flat_map(|c| c.iter()));
    }
    panic!("cloth {cloth} has no skinned mesh")
}

/// The matrices Bevy skins a mesh with: each joint's `GlobalTransform` times its inverse bind matrix.
fn joint_matrices(app: &App, entity: Entity) -> Vec<Mat4> {
    let skin = app.world().get::<SkinnedMesh>(entity).unwrap();
    let ibm =
        app.world().resource::<Assets<SkinnedMeshInverseBindposes>>().get(&skin.inverse_bindposes).unwrap();
    skin.joints
        .iter()
        .zip(ibm.iter())
        .map(|(joint, ibm)| app.world().get::<GlobalTransform>(*joint).unwrap().to_matrix() * *ibm)
        .collect()
}

/// What a garment's mesh holds: its bind positions, joints and weights.
fn bind_mesh(app: &App, entity: Entity) -> (Vec<Vec3>, Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let handle = &app.world().get::<Mesh3d>(entity).unwrap().0;
    let mesh = app.world().resource::<Assets<Mesh>>().get(handle).unwrap();
    let Some(VertexAttributeValues::Float32x3(p)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
        panic!()
    };
    let Some(VertexAttributeValues::Uint16x4(j)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX) else {
        panic!()
    };
    let Some(VertexAttributeValues::Float32x4(w)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT) else {
        panic!()
    };
    (p.iter().map(|v| Vec3::from_array(*v)).collect(), j.clone(), w.clone())
}

/// What a check of the drawn garments found: how many vertices were particles, triangle-bound and skinned to the body,
/// the drawn-against-reference distances' 95th percentile and worst, and how far the cloth was from its rest.
#[derive(Debug)]
struct Drawn {
    counts: [usize; 3],
    p95: f32,
    worst: f32,
    moved: f32,
}

/// Checks every garment bone of the scene root `root` against its particle, and every vertex of every garment, drawn
/// as the shader draws it, against where the reference solver puts it (its `binding`); the body-skinned vertices
/// (bound to nothing) against the skeleton moved rigidly by `offset`.
fn check_drawn(app: &App, root: Entity, offset: Vec3) -> Drawn {
    let runtime = app.world().get::<ClothRuntime>(root).unwrap();
    assert!(runtime.failure().is_none(), "{:?}", runtime.failure());
    let layers = runtime.stack().layers();
    let mut counts = [0; 3];
    let mut distances = Vec::new();
    let mut moved = 0.0_f32;
    for (i, layer) in layers.iter().enumerate() {
        let entity = garment(app, root, i);
        let mats = joint_matrices(app, entity);
        let skin = app.world().get::<SkinnedMesh>(entity).unwrap();
        let ibm = app
            .world()
            .resource::<Assets<SkinnedMeshInverseBindposes>>()
            .get(&skin.inverse_bindposes)
            .unwrap();
        let (bind, joints, weights) = bind_mesh(app, entity);
        let x = &layer.state.x;
        let bones = &layer.cloth.bones;
        // Each bone's matrix carries its bind position to its particle, by a rotation.
        for g in 0..bones.len() {
            let slot = bones.slot[g] as usize;
            let m = mats[slot];
            let bind_position = ibm[slot].inverse().w_axis.truncate();
            let p = Vec3::from_array(x[bones.particle[g] as usize]);
            assert!(
                m.transform_point3(bind_position).distance(p) < BONE_TOL,
                "cloth {i} bone {g}: its bind position is drawn at {}, its particle is at {p}",
                m.transform_point3(bind_position)
            );
            let r = bevy::math::Mat3::from_mat4(m);
            let error = (r * r.transpose() - bevy::math::Mat3::IDENTITY).abs().to_cols_array();
            assert!(error.iter().all(|e| *e < ORTHONORMAL_TOL), "cloth {i} bone {g}: {r} is not a rotation");
        }
        let binding = &layer.cloth.binding;
        for v in 0..bind.len() {
            let drawn = (0..4)
                .map(|k| mats[joints[v][k] as usize].transform_point3(bind[v]) * weights[v][k])
                .fold(Vec3::ZERO, |a, b| a + b);
            let expected = if binding.particle[v] != u32::MAX {
                counts[0] += 1;
                Vec3::from_array(x[binding.particle[v] as usize])
            } else if binding.triangle[v] != u32::MAX {
                counts[1] += 1;
                let [a, b, c] = layer.cloth.triangles[binding.triangle[v] as usize]
                    .map(|k| Vec3::from_array(x[k as usize]));
                let n = (b - a).cross(c - a).normalize();
                let w = binding.barycentric[v];
                a * w[0] + b * w[1] + c * w[2] + n * binding.offset[v]
            } else {
                counts[2] += 1;
                // Skinned to the body: the skeleton moved rigidly by `offset`, so the skin does the same to the bind.
                let expected = bind[v] + offset;
                assert!(
                    drawn.distance(expected) < BONE_TOL,
                    "cloth {i} vertex {v} is a body vertex drawn off the body"
                );
                expected
            };
            distances.push(drawn.distance(expected));
            moved = moved.max(expected.distance(bind[v] + offset));
        }
    }
    distances.sort_by(f32::total_cmp);
    let p95 = distances[(distances.len() * 95).div_ceil(100) - 1];
    let worst = *distances.last().unwrap();
    Drawn { counts, p95, worst, moved }
}

#[test]
fn the_hook_puts_a_character_on_the_scene_and_a_node_on_the_garment() {
    let mut app = app_with("cape.glb");
    assert!(update_until(&mut app, |app| {
        app.world_mut().query_filtered::<Entity, With<ClothCharacter>>().iter(app.world()).next().is_some()
    }));
    let nodes: Vec<usize> = app.world_mut().query::<&ClothNode>().iter(app.world()).map(|n| n.0).collect();
    assert_eq!(nodes, [0], "one cloth, so one marked node");
    assert!(app.world_mut().query::<&ClothRejected>().iter(app.world()).next().is_none());
}

#[test]
fn a_cape_is_built_stepped_and_drawn_by_its_bones_where_the_cloth_is() {
    let mut app = app_with("cape.glb");
    assert!(update_until(&mut app, |app| runtimes(app) == 1), "the scene never got a ClothRuntime");
    let root = roots(&mut app)[0];
    let entity = garment(&app, root, 0);
    let handle = app.world().get::<Mesh3d>(entity).unwrap().0.clone();
    let before = app.world().get::<ClothRuntime>(root).unwrap().substeps();
    let (rest, ..) = bind_mesh(&app, entity);
    let bones = app.world().get::<ClothRuntime>(root).unwrap().bones().count();
    assert_eq!(bones, 79, "the cape's garment bones");
    // Sway the whole character: the cloth swings, and the skin draws every vertex where the cloth is.
    let top = tops(&mut app)[0];
    let offset = sway(&mut app, top, 90);
    let runtime = app.world().get::<ClothRuntime>(root).unwrap();
    assert_eq!(runtime.substeps() - before, 90 * 8, "a fixed 1/60 s frame is eight substeps");
    let drawn = check_drawn(&mut app, root, offset);
    assert_eq!(drawn.counts, [317, 0, 0], "the cape's vertices are its particles");
    assert!(drawn.moved > MIN_MOVE, "the cloth should have moved against the garment's rest: {drawn:?}");
    assert!(drawn.p95 <= SKIN_P95_TOL && drawn.worst <= SKIN_WORST_TOL, "{drawn:?}");
    // The mesh is the file's, drawn by its skin: the plugin neither copies nor writes it.
    assert_eq!(app.world().get::<Mesh3d>(entity).unwrap().0, handle);
    assert_eq!(bind_mesh(&app, entity).0, rest, "the mesh's positions are the bind's");
    println!("cape: {drawn:?}");
}

#[test]
fn a_skirt_vertex_is_a_particle_a_triangle_or_skinned_and_each_is_drawn_where_the_cloth_is() {
    let mut app = app_with("skirt_cape.glb");
    assert!(update_until(&mut app, |app| runtimes(app) == 1), "the scene never got a ClothRuntime");
    let root = roots(&mut app)[0];
    let top = tops(&mut app)[0];
    let offset = sway(&mut app, top, 120);
    let runtime = app.world().get::<ClothRuntime>(root).unwrap();
    let layers = runtime.stack().layers();
    assert_eq!(layers.len(), 2);
    assert!(!layers[1].cloth.sim_rows.is_empty(), "the cape reads the skirt's surface");
    assert_eq!(runtime.bones().count(), 112 + 51, "the skirt's and the cape's garment bones");
    let drawn = check_drawn(&mut app, root, offset);
    assert_eq!(drawn.counts.iter().sum::<usize>(), 3393 + 204);
    assert!(
        drawn.counts[1] > 0,
        "a skirt has more vertices than particles, so some sit on the proxy's triangles"
    );
    assert!(drawn.counts[2] > 0, "the skirt's waistband keeps its body weights");
    assert!(drawn.moved > MIN_MOVE, "{drawn:?}");
    assert!(drawn.p95 <= SKIN_P95_TOL && drawn.worst <= SKIN_WORST_TOL, "{drawn:?}");
    println!("skirt and cape: {drawn:?}");
}

#[test]
fn two_spawns_of_one_file_drive_their_own_bones() {
    let mut app = app_in(&fixtures(), "cape.glb", 2, ClothTimestep::Fixed(STEP_S));
    assert!(update_until(&mut app, |app| runtimes(app) == 2), "two scenes should each get a ClothRuntime");
    let roots = roots(&mut app);
    let bones: Vec<Vec<Entity>> = roots
        .iter()
        .map(|r| app.world().get::<ClothRuntime>(*r).unwrap().bones().map(|(_, _, e)| e).collect())
        .collect();
    assert!(bones[0].iter().all(|e| !bones[1].contains(e)), "two instances must not drive one bone");
    // Sway one spawn only: each instance's bones follow its own cloth.
    let top = tops(&mut app)[0];
    let offset = sway(&mut app, top, 60);
    let offsets: Vec<Vec3> =
        roots.iter().map(|&r| app.world().get::<GlobalTransform>(r).unwrap().translation()).collect();
    for (root, at) in roots.iter().zip(offsets) {
        let drawn = check_drawn(&mut app, *root, at);
        assert!(drawn.p95 <= SKIN_P95_TOL && drawn.worst <= SKIN_WORST_TOL, "{drawn:?}");
    }
    assert!(offset.length() > 0.0);
}

#[test]
fn a_scaled_scene_does_not_step_and_says_so() {
    let mut app = app_with("cape.glb");
    assert!(update_until(&mut app, |app| runtimes(app) == 1));
    let root = roots(&mut app)[0];
    let top = tops(&mut app)[0];
    for _ in 0..10 {
        app.update();
    }
    let ran = app.world().get::<ClothRuntime>(root).unwrap().substeps();
    assert!(ran > 0);
    app.world_mut().get_mut::<Transform>(top).unwrap().scale = Vec3::splat(2.0);
    for _ in 0..10 {
        app.update();
    }
    assert_eq!(
        app.world().get::<ClothRuntime>(root).unwrap().substeps(),
        ran,
        "a scaled character must not step"
    );
    app.world_mut().get_mut::<Transform>(top).unwrap().scale = Vec3::ONE;
    for _ in 0..10 {
        app.update();
    }
    assert!(
        app.world().get::<ClothRuntime>(root).unwrap().substeps() > ran,
        "and steps again when the scale is gone"
    );
}
