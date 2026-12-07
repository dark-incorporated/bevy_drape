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
