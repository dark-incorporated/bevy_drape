//! Steps a dressed GLB's cloth headless while one joint turns, and writes every frame's particle positions and the
//! matrices Bevy skins each garment with.
//!
//! It runs the plugin as the tests do (`MinimalPlugins`, no GPU), on a fixed 1/60 s frame, and writes JSON for
//! `examples/reference_compare.py`, which runs golem's reference solver over the same motion and compares, and for
//! `tests/bones_parity.py`, which drives the garment bones again from the file's `bones` block and compares.
//!
//! ```text
//! cargo run --release --example dump -- glb=skirt_cape.glb out=bevy.json bone=mixamorig:Spine axis=y deg=50 frames=120
//! ```
//!
//! Arguments (`key=value`): `glb`, `out`, `bone` (a node name), `axis` (`x`, `y`, `z`; default `y`), `deg` (the angle at
//! the end; default 50), `frames` (animation frames; default 120), `settle` (frames at rest first; default 30).
//! Each record has `substeps` (the cloth's total), `angle_deg` (the angle the last frame was stepped with), `x`, one
//! list of `[x, y, z]` per cloth, and `joints`, one list per cloth of the matrices its garment's skin draws with after
//! transform propagation (each joint's `GlobalTransform` times its inverse bind matrix: the shader's), one per slot of
//! the skin, 16 numbers each, column-major.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy::asset::{AssetPlugin, AssetServer};
use bevy::ecs::name::Name;
use bevy::gltf::{GltfAssetLabel, GltfPlugin};
use bevy::image::{CompressedImageFormatSupport, CompressedImageFormats, ImagePlugin};
use bevy::mesh::MeshPlugin;
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::prelude::*;
use bevy::transform::TransformPlugin;
use bevy::world_serialization::{WorldAssetRoot, WorldSerializationPlugin};
use bevy_drape::{ClothNode, ClothPlugin, ClothRuntime, ClothTimestep, GolemAttributes};
use std::collections::HashMap;
use std::time::Duration;

/// One cloth frame, seconds.
const FRAME_S: f32 = 1.0 / 60.0;
/// Frames to wait for the scene to load.
const LOAD_FRAMES_MAX: u32 = 3000;

fn main() {
    let args: HashMap<String, String> = std::env::args()
        .skip(1)
        .map(|a| {
            let (k, v) = a.split_once('=').expect("key=value");
            (k.to_owned(), v.to_owned())
        })
        .collect();
    let get = |k: &str| args.get(k).unwrap_or_else(|| panic!("{k}=... is required")).clone();
    let number = |k: &str, default: f32| args.get(k).map_or(default, |v| v.parse().expect("a number"));
    let glb = std::path::PathBuf::from(get("glb")).canonicalize().expect("the glb");
    let (bone, out) = (get("bone"), get("out"));
    let axis = match args.get("axis").map_or("y", String::as_str) {
        "x" => Vec3::X,
        "y" => Vec3::Y,
        "z" => Vec3::Z,
        other => panic!("axis={other}: x, y or z"),
    };
    let (deg, frames, settle) =
        (number("deg", 50.0), number("frames", 120.0) as u32, number("settle", 30.0) as u32);

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin { file_path: glb.parent().unwrap().to_string_lossy().into_owned(), ..Default::default() },
        MeshPlugin,
        ImagePlugin::default(),
        GltfPlugin::default().with_golem_attributes(),
        WorldSerializationPlugin,
        ClothPlugin { timestep: ClothTimestep::Fixed(FRAME_S) },
    ))
    .insert_resource(CompressedImageFormatSupport(CompressedImageFormats::NONE));
    app.finish();
    app.cleanup();
    let file = glb.file_name().unwrap().to_string_lossy().into_owned();
    let handle = app.world().resource::<AssetServer>().load(GltfAssetLabel::Scene(0).from_asset(file));
    app.world_mut().spawn(WorldAssetRoot(handle));

    let mut ready = false;
    for _ in 0..LOAD_FRAMES_MAX {
        app.update();
        if app.world_mut().query::<&ClothRuntime>().iter(app.world()).next().is_some() {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(ready, "the scene never got a ClothRuntime");
    let bone = app
        .world_mut()
        .query::<(Entity, &Name)>()
        .iter(app.world())
        .find(|(_, n)| n.as_str() == bone)
        .map(|(e, _)| e)
        .expect("a node with that name");
    let rest = app.world().get::<Transform>(bone).unwrap().rotation;

    // Each cloth's garment: the skinned mesh under its node.
    let mut garments: Vec<(usize, Entity)> = Vec::new();
    let nodes: Vec<(Entity, ClothNode)> =
        app.world_mut().query::<(Entity, &ClothNode)>().iter(app.world()).map(|(e, n)| (e, *n)).collect();
    for (node, ClothNode(cloth)) in nodes {
        let mut stack = vec![node];
        while let Some(e) = stack.pop() {
            if app.world().get::<SkinnedMesh>(e).is_some() {
                garments.push((cloth, e));
                break;
            }
            stack.extend(app.world().get::<Children>(e).into_iter().flat_map(|c| c.iter()));
        }
    }
    garments.sort_by_key(|(cloth, _)| *cloth);

    let mut records = Vec::new();
    let mut record = |app: &mut App, angle: f32| {
        let runtime = app.world_mut().query::<&ClothRuntime>().iter(app.world()).next().unwrap();
        assert!(runtime.failure().is_none(), "{:?}", runtime.failure());
        let x: Vec<_> = runtime.stack().layers().iter().map(|l| l.state.x.clone()).collect();
        let joints: Vec<Vec<[f32; 16]>> = garments
            .iter()
            .map(|(_, entity)| {
                let skin = app.world().get::<SkinnedMesh>(*entity).unwrap();
                let ibm = app
                    .world()
                    .resource::<Assets<SkinnedMeshInverseBindposes>>()
                    .get(&skin.inverse_bindposes)
                    .unwrap();
                skin.joints
                    .iter()
                    .zip(ibm.iter())
                    .map(|(j, m)| {
                        (app.world().get::<GlobalTransform>(*j).unwrap().to_matrix() * *m).to_cols_array()
                    })
                    .collect()
            })
            .collect();
        records.push(
            serde_json::json!({ "substeps": runtime.substeps(), "angle_deg": angle, "x": x, "joints": joints }),
        );
    };
    for _ in 0..settle {
        app.update();
    }
    record(&mut app, 0.0);
    for k in 1..=frames {
        let angle = deg * k as f32 / frames as f32;
        app.world_mut().get_mut::<Transform>(bone).unwrap().rotation =
            rest * Quat::from_axis_angle(axis, angle.to_radians());
        app.update();
        record(&mut app, angle);
    }
    std::fs::write(&out, serde_json::to_string(&records).unwrap()).expect("the output file");
    println!("{} records to {out}", records.len());
}
