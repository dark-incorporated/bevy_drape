//! What the integration tests share: an app that loads a fixture through Bevy's glTF loader, the means to tamper with a
//! fixture's JSON, and a capture of the log.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use bevy::app::App;
use bevy::asset::{AssetPlugin, AssetServer};
use bevy::ecs::prelude::{Commands, Entity, Res, Resource, With};
use bevy::gltf::{GltfAssetLabel, GltfPlugin};
use bevy::image::{CompressedImageFormatSupport, CompressedImageFormats, ImagePlugin};
use bevy::log::tracing::subscriber::set_global_default;
use bevy::log::tracing_subscriber::{self, fmt::MakeWriter};
use bevy::mesh::MeshPlugin;
use bevy::prelude::{MinimalPlugins, Startup};
use bevy::transform::TransformPlugin;
use bevy::world_serialization::{WorldAssetRoot, WorldSerializationPlugin};
use bevy_drape::{ClothPlugin, ClothRuntime, ClothTimestep, GolemAttributes};
use core::time::Duration;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// One frame at 60 Hz, seconds.
pub const STEP_S: f32 = 1.0 / 60.0;
/// The frames to wait for the glTF to load before giving up.
pub const LOAD_FRAMES_MAX: u32 = 3000;

/// The fixtures the crate ships.
pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

#[derive(Resource)]
pub struct ModelFile(pub String);

/// How many copies of the scene to spawn.
#[derive(Resource)]
pub struct Copies(pub usize);

fn spawn(mut commands: Commands, assets: Res<AssetServer>, file: Res<ModelFile>, copies: Res<Copies>) {
    for _ in 0..copies.0 {
        commands.spawn(WorldAssetRoot(assets.load(GltfAssetLabel::Scene(0).from_asset(file.0.clone()))));
    }
}

/// An app that spawns `file` (relative to `dir`) `copies` times, with the cloth plugin on a fixed 60 Hz step and golem's
/// vertex attributes registered, as a game loads golem's files.
pub fn app_in(dir: &Path, file: &str, copies: usize, timestep: ClothTimestep) -> App {
    app_loading(dir, file, copies, timestep, GltfPlugin::default().with_golem_attributes())
}

/// [`app_in`] with the glTF plugin given.
pub fn app_loading(dir: &Path, file: &str, copies: usize, timestep: ClothTimestep, gltf: GltfPlugin) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin { file_path: dir.to_string_lossy().into_owned(), ..Default::default() },
        MeshPlugin,
        ImagePlugin::default(),
        gltf,
        WorldSerializationPlugin,
        ClothPlugin { timestep },
    ))
    // A headless app has no RenderPlugin to say which compressed formats the GPU reads: none.
    .insert_resource(CompressedImageFormatSupport(CompressedImageFormats::NONE))
    .insert_resource(ModelFile(file.to_owned()))
    .insert_resource(Copies(copies))
    .add_systems(Startup, spawn);
    app.finish();
    app.cleanup();
    app
}

pub fn app_with(file: &str) -> App {
    app_in(&fixtures(), file, 1, ClothTimestep::Fixed(STEP_S))
}

pub fn update_until(app: &mut App, mut done: impl FnMut(&mut App) -> bool) -> bool {
    for _ in 0..LOAD_FRAMES_MAX {
        app.update();
        if done(app) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    false
}

/// The number of scene roots whose cloth has been built.
pub fn runtimes(app: &mut App) -> usize {
    app.world_mut().query_filtered::<Entity, With<ClothRuntime>>().iter(app.world()).count()
}

/// Splits a GLB into its JSON and its BIN chunk.
pub fn glb_parts(bytes: &[u8]) -> (serde_json::Value, Vec<u8>) {
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
    let bin_at = 20 + json_len;
    let bin_len = u32::from_le_bytes(bytes[bin_at..bin_at + 4].try_into().unwrap()) as usize;
    (json, bytes[bin_at + 8..bin_at + 8 + bin_len].to_vec())
}

/// Joins a JSON and a BIN chunk into a GLB.
pub fn glb_join(json: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut js = serde_json::to_vec(json).unwrap();
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);
    out
}

/// The fixture `name` with `edit` applied to its JSON.
pub fn tampered(name: &str, edit: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let bytes = std::fs::read(fixtures().join(name)).unwrap();
    let (mut json, bin) = glb_parts(&bytes);
    edit(&mut json);
    glb_join(&json, &bin)
}

/// The extension's first cloth.
pub fn cloth(json: &mut serde_json::Value) -> &mut serde_json::Value {
    &mut json["extensions"]["DARKINC_xpbd_cloth"]["cloths"][0]
}

/// The byte offset of an accessor's first element in the BIN chunk.
pub fn offset_of(json: &serde_json::Value, accessor: usize) -> usize {
    let a = &json["accessors"][accessor];
    let view = &json["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
    view["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize
}

/// The bytes of accessor `a`, `row_bytes` a row.
fn accessor_bytes<'b>(json: &serde_json::Value, bin: &'b [u8], a: usize, row_bytes: usize) -> &'b [u8] {
    let at = offset_of(json, a);
    &bin[at..at + json["accessors"][a]["count"].as_u64().unwrap() as usize * row_bytes]
}

/// Appends `bytes`, `count` rows of `kind` (`"SCALAR"`, `"VEC3"`, ...) of `component` (a glTF component type), to the
/// BIN chunk as a new accessor, and returns its index.
fn push_accessor(
    json: &mut serde_json::Value,
    bin: &mut Vec<u8>,
    bytes: &[u8],
    count: usize,
    component: u32,
    kind: &str,
) -> usize {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let views = json["bufferViews"].as_array_mut().unwrap();
    views.push(serde_json::json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()}));
    let view = views.len() - 1;
    bin.extend_from_slice(bytes);
    json["buffers"][0]["byteLength"] = serde_json::json!(bin.len());
    let accessors = json["accessors"].as_array_mut().unwrap();
    accessors.push(
        serde_json::json!({"bufferView": view, "componentType": component, "count": count, "type": kind}),
    );
    accessors.len() - 1
}

/// glTF's component types.
const FLOAT: u32 = 5126;
const UNSIGNED_INT: u32 = 5125;
const UNSIGNED_SHORT: u32 = 5123;

/// The fixture `name` with a ceiling (spec 4.3) on its first cloth, in the arrays golem writes: a row of `standoff` on
/// every free particle, under a shell `offset` outside the file's skin surface (each vertex moved along its
/// area-weighted normal, carried by the same joints and weights, in its own accessors), its triangles reversed so that
/// it is wound inward. No outfit golem ships gives `regular_male` a ceiling (a belt over a dress, the townsfolk, the
/// traveller with gloves, a skirt or a dress with boots and a cape with a scarf were drafted at `golem_mcp` `df9f1adb`:
/// none has a ceiling row), so the tests that need one build it on golem's own file.
pub fn with_ceiling(name: &str, offset: f32, standoff: f32) -> Vec<u8> {
    let bytes = std::fs::read(fixtures().join(name)).unwrap();
    let (mut json, mut bin) = glb_parts(&bytes);
    let surface = json["extensions"]["DARKINC_xpbd_cloth"]["surface"].clone();
    let index = |key: &str| surface[key].as_u64().unwrap() as usize;
    let f32s =
        |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
    let u32s =
        |b: &[u8]| b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
    let position = f32s(accessor_bytes(&json, &bin, index("position"), 12));
    let triangles = u32s(accessor_bytes(&json, &bin, index("triangles"), 12));
    let joints = accessor_bytes(&json, &bin, index("joints"), 8).to_vec();
    let weights = accessor_bytes(&json, &bin, index("weights"), 16).to_vec();
    let vertices = position.len() / 3;

    let at = |v: u32| core::array::from_fn::<f64, 3, _>(|k| f64::from(position[3 * v as usize + k]));
    let mut normal = vec![[0.0_f64; 3]; vertices];
    for t in triangles.chunks_exact(3) {
        let (a, b, c) = (at(t[0]), at(t[1]), at(t[2]));
        let (e, f) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        let n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
        for &v in t {
            (0..3).for_each(|k| normal[v as usize][k] += n[k]);
        }
    }
    let mut shell = Vec::with_capacity(position.len() * 4);
    for (v, n) in normal.iter().enumerate() {
        let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        for k in 0..3 {
            let moved = f64::from(position[3 * v + k]) + n[k] / length * f64::from(offset);
            shell.extend_from_slice(&(moved as f32).to_le_bytes());
        }
    }
    let inward: Vec<u8> =
        triangles.chunks_exact(3).flat_map(|t| [t[0], t[2], t[1]]).flat_map(u32::to_le_bytes).collect();

    let mass = cloth(&mut json)["particles"]["inverseMass"].as_u64().unwrap() as usize;
    let inverse_mass = f32s(accessor_bytes(&json, &bin, mass, 4));
    let free: Vec<u32> = (0..inverse_mass.len() as u32).filter(|&i| inverse_mass[i as usize] > 0.0).collect();
    let rows: Vec<u8> = free.iter().flat_map(|i| i.to_le_bytes()).collect();
    let standoffs: Vec<u8> = free.iter().flat_map(|_| standoff.to_le_bytes()).collect();

    let ceiling = serde_json::json!({
        "particle": push_accessor(&mut json, &mut bin, &rows, free.len(), UNSIGNED_INT, "SCALAR"),
        "standoff": push_accessor(&mut json, &mut bin, &standoffs, free.len(), FLOAT, "SCALAR"),
        "surface": {
            "position": push_accessor(&mut json, &mut bin, &shell, vertices, FLOAT, "VEC3"),
            "joints": push_accessor(&mut json, &mut bin, &joints, vertices, UNSIGNED_SHORT, "VEC4"),
            "weights": push_accessor(&mut json, &mut bin, &weights, vertices, FLOAT, "VEC4"),
            "triangles": push_accessor(&mut json, &mut bin, &inward, triangles.len() / 3, UNSIGNED_INT, "VEC3"),
        },
    });
    cloth(&mut json)["ceiling"] = ceiling;
    glb_join(&json, &bin)
}

/// The log of this process, captured. A global subscriber is installed once for a process, so a test binary that
/// reads the log holds one test.
#[derive(Clone, Default)]
pub struct Log(Arc<Mutex<Vec<u8>>>);

impl Log {
    /// A capture installed as the process's global subscriber.
    pub fn install() -> Self {
        let log = Self::default();
        set_global_default(tracing_subscriber::fmt().with_writer(log.clone()).with_ansi(false).finish())
            .unwrap();
        log
    }

    /// Everything logged so far.
    pub fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

impl Write for Log {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for Log {
    type Writer = Log;
    fn make_writer(&'a self) -> Log {
        self.clone()
    }
}
