//! golem's own vertex attributes: a dressed file whose skinned top carries `_GOLEM_HM08`, as every mesh golem builds
//! from MPFB2's base mesh does, loads with no `WARN` and the attribute in its mesh when the glTF plugin is given
//! `with_golem_attributes`, and with Bevy's `Unknown vertex attribute` warning and without the attribute when it is
//! not. It is the only test in this binary, because a global log subscriber is installed once for the process.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::app::App;
use bevy::asset::Assets;
use bevy::gltf::GltfPlugin;
use bevy::mesh::{Mesh, VertexAttributeValues};
use bevy_drape::{ATTRIBUTE_GOLEM_HM08, ClothTimestep, GolemAttributes};
use common::*;
use serde_json::json;
use std::path::Path;

/// The fixture's skinned mesh that is given the attribute: a layer the cloth reads but does not move, as golem's
/// `Body` is.
const MESH: &str = "garment_0_top";
/// Vertices of MPFB2's `hm08` base mesh: golem's ids are below it.
const HM08_VERTICES: u32 = 19_158;
/// glTF's `FLOAT` component type and `ARRAY_BUFFER` target, as golem writes the attribute.
const FLOAT: u32 = 5126;
const ARRAY_BUFFER: u32 = 34962;
/// The file the test writes.
const FILE: &str = "hm08.glb";

/// `traveller.glb` with `_GOLEM_HM08` added to [`MESH`]'s primitive, and the ids written.
fn with_hm08() -> (Vec<u8>, Vec<f32>) {
    let (mut json, mut bin) = glb_parts(&std::fs::read(fixtures().join("traveller.glb")).unwrap());
    let mesh = json["meshes"].as_array().unwrap().iter().position(|m| m["name"] == MESH).unwrap();
    let position = json["meshes"][mesh]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize;
    let count = json["accessors"][position]["count"].as_u64().unwrap() as u32;
    let ids: Vec<f32> = (0..count).map(|i| (i % HM08_VERTICES) as f32).collect();
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let offset = bin.len();
    bin.extend(ids.iter().flat_map(|id| id.to_le_bytes()));
    let views = json["bufferViews"].as_array_mut().unwrap();
    views.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": count * 4, "target": ARRAY_BUFFER}));
    let view = views.len() - 1;
    let accessors = json["accessors"].as_array_mut().unwrap();
    accessors.push(json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": "SCALAR"}));
    let accessor = accessors.len() - 1;
    json["meshes"][mesh]["primitives"][0]["attributes"]["_GOLEM_HM08"] = accessor.into();
    json["buffers"][0]["byteLength"] = bin.len().into();
    (glb_join(&json, &bin), ids)
}

/// An app that has loaded and built [`FILE`] in `dir` with `gltf`.
fn loaded(dir: &Path, gltf: GltfPlugin) -> App {
    let mut app = app_loading(dir, FILE, 1, ClothTimestep::Fixed(STEP_S), gltf);
    assert!(update_until(&mut app, |app| runtimes(app) == 1), "the scene never got a ClothRuntime");
    app
}

/// The `_GOLEM_HM08` values of every mesh asset that has them.
fn hm08_meshes(app: &App) -> Vec<Vec<f32>> {
    let meshes = app.world().resource::<Assets<Mesh>>();
    meshes
        .iter()
        .filter_map(|(_, mesh)| match mesh.attribute(ATTRIBUTE_GOLEM_HM08) {
            Some(VertexAttributeValues::Float32(ids)) => Some(ids.clone()),
            Some(other) => panic!("_GOLEM_HM08 loaded as {other:?}, not Float32"),
            None => None,
        })
        .collect()
}

#[test]
fn hm08_loads_silently_into_the_mesh_when_registered_and_is_warned_about_and_dropped_when_not() {
    let log = Log::install();
    let (bytes, ids) = with_hm08();
    let dir = std::env::temp_dir().join(format!("bevy_drape_golem_attributes_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(FILE), bytes).unwrap();

    let registered = loaded(&dir, GltfPlugin::default().with_golem_attributes());
    assert_eq!(hm08_meshes(&registered), vec![ids], "the top's mesh carries the ids as written");
    let text = log.text();
    let bad: Vec<&str> = text.lines().filter(|l| l.contains(" WARN ") || l.contains("ERROR")).collect();
    assert!(bad.is_empty(), "the registered load logged:\n{}", bad.join("\n"));

    // The control: Bevy's own plugin warns about the attribute and drops it, so the capture above can see the warning.
    let plain = loaded(&dir, GltfPlugin::default());
    assert!(hm08_meshes(&plain).is_empty());
    let text = log.text();
    assert!(text.contains("Unknown vertex attribute _GOLEM_HM08"), "the plain load logged:\n{text}");
    std::fs::remove_dir_all(&dir).ok();
}
