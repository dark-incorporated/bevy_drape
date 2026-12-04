//! The plugin on a real `App`: a dressed GLB that `golem_mcp` wrote is loaded through Bevy's glTF hook, spawned as a
//! scene, moved by a system that sways the character, and the meshes the plugin writes are checked against the
//! cloth's own state, in the world space the renderer will draw them in.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::app::App;
use bevy::asset::{Assets, Handle};
use bevy::ecs::prelude::{Entity, With};
use bevy::math::Vec3;
use bevy::mesh::skinning::SkinnedMesh;
use bevy::mesh::{Mesh, Mesh3d, VertexAttributeValues};
use bevy::transform::components::{GlobalTransform, Transform};
use bevy::world_serialization::WorldAssetRoot;
use bevy_drape::{ClothCharacter, ClothNode, ClothRejected, ClothRuntime, ClothTimestep};
use common::*;

/// How far a written vertex may be from where it should be, in the file's units (about 0.5 m per unit of the
/// fixture's body is 0.55 of a metre: a tenth of a millimetre).
const POSITION_TOL: f32 = 1.0e-4;

/// The scene root: the entity that holds the runtime.
fn root(app: &mut App) -> Entity {
    app.world_mut().query_filtered::<Entity, With<ClothRuntime>>().iter(app.world()).next().unwrap()
}

fn positions(app: &App, handle: &Handle<Mesh>) -> Vec<Vec3> {
    match app.world().resource::<Assets<Mesh>>().get(handle).unwrap().attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(VertexAttributeValues::Float32x3(v)) => v.iter().map(|p| Vec3::from_array(*p)).collect(),
        other => panic!("POSITION is {other:?}"),
    }
}

/// The positions of the glTF's own meshes (the ones that still carry joints), by vertex count.
fn originals(app: &App) -> Vec<Vec<Vec3>> {
    let meshes = app.world().resource::<Assets<Mesh>>();
    meshes
        .iter()
        .filter(|(_, m)| m.attribute(Mesh::ATTRIBUTE_JOINT_INDEX).is_some())
        .map(|(_, m)| match m.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(v)) => v.iter().map(|p| Vec3::from_array(*p)).collect(),
            _ => panic!("no positions"),
        })
        .collect()
}

/// Moves the scene's top entity along x for `frames` frames, and returns the offset it ends at.
fn sway(app: &mut App, frames: u32) -> Vec3 {
    let top =
        app.world_mut().query_filtered::<Entity, With<WorldAssetRoot>>().iter(app.world()).next().unwrap();
    let mut offset = Vec3::ZERO;
    for frame in 0..frames {
        offset = Vec3::new(0.3 * (frame as f32 * 0.07).sin(), 0.0, 0.0);
        app.world_mut().get_mut::<Transform>(top).unwrap().translation = offset;
        app.update();
    }
    offset
}

/// Checks every vertex of every garment of the scene against where the cloth says it is, in world space, and
/// returns how many vertices were particles, triangle-bound and skinned by the CPU.
fn check_written(app: &mut App, root: Entity, offset: Vec3) -> [usize; 3] {
    let mut counts = [0; 3];
    let originals = originals(app);
    let mesh_entities: Vec<(Entity, Handle<Mesh>)> = app
        .world_mut()
        .query::<(Entity, &Mesh3d)>()
        .iter(app.world())
        .map(|(e, m)| (e, m.0.clone()))
        .collect();
    let runtime = app.world().get::<ClothRuntime>(root).unwrap();
    for (i, handle) in runtime.meshes().enumerate() {
        let layer = &runtime.stack().layers()[i];
        let (entity, _) =
            mesh_entities.iter().find(|(_, h)| h == handle).expect("an entity draws the instance's mesh");
        let world = app.world().get::<GlobalTransform>(*entity).unwrap();
        let local = positions(app, handle);
        let original = originals.iter().find(|o| o.len() == local.len()).expect("the glTF's own mesh");
        let x = &layer.state.x;
        let binding = &layer.cloth.binding;
        for (v, p) in local.iter().enumerate() {
            let drawn = world.transform_point(*p);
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
                // Skinned: the skeleton moved rigidly by `offset`, so the skin does the same to the bind pose.
                original[v] + offset
            };
            assert!(
                drawn.distance(expected) < POSITION_TOL,
                "cloth {i} vertex {v} is drawn at {drawn} and the cloth puts it at {expected}"
            );
        }
    }
    counts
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
fn a_cape_is_built_stepped_and_drawn_where_the_cloth_is() {
    let mut app = app_with("cape.glb");
    assert!(update_until(&mut app, |app| runtimes(app) == 1), "the scene never got a ClothRuntime");
    let root = root(&mut app);
    let handle = app.world().get::<ClothRuntime>(root).unwrap().meshes().next().unwrap().clone();
    // The instance draws its own copy of the mesh, with no skin.
    let (entity, _) =
        app.world_mut().query::<(Entity, &Mesh3d)>().iter(app.world()).find(|(_, m)| m.0 == handle).unwrap();
    app.update();
    assert!(app.world().get::<SkinnedMesh>(entity).is_none(), "the skin must be gone");
    {
        let meshes = app.world().resource::<Assets<Mesh>>();
        let mesh = meshes.get(&handle).unwrap();
        assert!(
            mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX).is_none()
                && mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT).is_none()
        );
    }
    // At rest the cloth is the garment as it was authored.
    let before = app.world().get::<ClothRuntime>(root).unwrap().substeps();
    let rest = check_written(&mut app, root, Vec3::ZERO);
    assert_eq!(rest, [204, 0, 0], "the cape's vertices are its particles");
    let first = positions(&app, &handle);
    // Sway the whole character: the cloth swings, and every vertex is drawn where the cloth is.
    let offset = sway(&mut app, 90);
    let runtime = app.world().get::<ClothRuntime>(root).unwrap();
    assert_eq!(runtime.substeps() - before, 90 * 8, "a fixed 1/60 s frame is eight substeps");
    assert!(runtime.failure().is_none(), "{:?}", runtime.failure());
    assert_eq!(check_written(&mut app, root, offset), [204, 0, 0]);
    let now = positions(&app, &handle);
    let moved = now.iter().zip(&first).map(|(a, b)| a.distance(*b)).fold(0.0_f32, f32::max);
    assert!(moved > 1.0e-3, "the cloth should have moved against the garment's own frame (moved {moved})");
    let meshes = app.world().resource::<Assets<Mesh>>();
    let Some(VertexAttributeValues::Float32x3(normals)) =
        meshes.get(&handle).unwrap().attribute(Mesh::ATTRIBUTE_NORMAL)
    else {
        panic!("no normals")
    };
    assert!(normals.iter().all(|n| (Vec3::from_array(*n).length() - 1.0).abs() < 1e-3), "normals stay unit");
}

#[test]
fn a_skirt_vertex_is_a_particle_a_triangle_or_skinned() {
    let mut app = app_with("skirt_cape.glb");
    assert!(update_until(&mut app, |app| runtimes(app) == 1), "the scene never got a ClothRuntime");
    let root = root(&mut app);
    app.update();
    let offset = sway(&mut app, 120);
    let runtime = app.world().get::<ClothRuntime>(root).unwrap();
    assert!(runtime.failure().is_none(), "{:?}", runtime.failure());
    let layers = runtime.stack().layers();
    assert_eq!(layers.len(), 2);
    assert!(!layers[1].cloth.sim_rows.is_empty(), "the cape reads the skirt's surface");
    assert!(layers.iter().all(|l| l.state.x.iter().flatten().all(|v| v.is_finite())));
    let [particles, triangles, skinned] = check_written(&mut app, root, offset);
    assert_eq!(particles + triangles + skinned, 3393 + 204);
    assert!(triangles > 0, "a skirt has more vertices than particles, so some sit on the proxy's triangles");
}

#[test]
fn two_spawns_of_one_file_have_their_own_meshes() {
    let mut app = app_in(&fixtures(), "cape.glb", 2, ClothTimestep::Fixed(STEP_S));
    assert!(update_until(&mut app, |app| runtimes(app) == 2), "two scenes should each get a ClothRuntime");
    let handles: Vec<_> = app
        .world_mut()
        .query::<&ClothRuntime>()
        .iter(app.world())
        .map(|r| r.meshes().next().unwrap().id())
        .collect();
    assert_ne!(handles[0], handles[1], "two instances must not write one mesh");
}

#[test]
fn a_scaled_scene_does_not_step_and_says_so() {
    let mut app = app_with("cape.glb");
    assert!(update_until(&mut app, |app| runtimes(app) == 1));
    let root = root(&mut app);
    let top =
        app.world_mut().query_filtered::<Entity, With<WorldAssetRoot>>().iter(app.world()).next().unwrap();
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
