//! The runtime's cost per character at 60 Hz (plan section 8.3): milliseconds per frame on the fixtures' cloths.
//!
//! `cargo bench --bench runtime` (release profile). Two figures per fixture:
//!
//! * **stack**: the pose layer, the skin pick and the step for one frame (8 substeps, every cloth of the character,
//!   one thread), with the skeleton swaying 5 cm at 1 Hz and its odd joints turning a little, so that the skin is
//!   not rigid and the pick follows the body;
//! * **bones**: the fit of every garment bone of the character to its stencil, on the stack's state after that
//!   motion (the arithmetic of `ClothSystems::Drive`, without the `Transform` writes);
//! * **frame**: one `App::update()` of a headless app that holds the character, with the plugin minus the same
//!   app without it. That difference is everything the plugin adds to a frame: the world matrices of the skeleton
//!   and the garments, the skinning matrices, the stack, and driving the garment bones (their fit to the particles
//!   and their `Transform`s), plus the propagation of those `Transform`s. (The GPU skinning that draws the garment
//!   is Bevy's, and a headless app has none.)
//!
//! Each figure is the median and the 95th percentile of the time of each of [`REPEATS`] x [`FRAMES`] frames, after
//! [`WARMUP_FRAMES`] warm-up frames: the machine runs other jobs, and the median is the figure they touch least. Under
//! each stack row are the sizes its cost scales with (see the README's § Cost).

#![allow(clippy::unwrap_used, clippy::expect_used, dead_code)]

#[path = "../tests/common/mod.rs"]
mod common;

use bevy::app::App;
use bevy::asset::AssetPlugin;
use bevy::ecs::prelude::{Entity, With};
use bevy::gltf::gltf::Gltf;
use bevy::image::{CompressedImageFormatSupport, CompressedImageFormats, ImagePlugin};
use bevy::mesh::MeshPlugin;
use bevy::prelude::{IntoScheduleConfigs, MinimalPlugins, PostUpdate, Startup};
use bevy::transform::TransformPlugin;
use bevy::transform::components::Transform;
use bevy::world_serialization::{WorldAssetRoot, WorldSerializationPlugin};
use bevy_drape::skin::Skinning;
use bevy_drape::{ClothPlugin, ClothRuntime, ClothStack, ClothSystems, ClothTimestep, export};
use common::*;
use std::hint::black_box;
use std::time::Instant;

const WARMUP_FRAMES: usize = 60;
const FRAMES: usize = 120;
const REPEATS: usize = 9;
/// Joints of the fixtures' body skin; the step reads no garment bone.
const JOINTS: usize = 22;
/// The sway's amplitude in file units and its frequency.
const SWAY: f32 = 0.05;
const SWAY_HZ: f32 = 1.0;

fn sway(frame: usize) -> f32 {
    SWAY * (core::f32::consts::TAU * SWAY_HZ * frame as f32 / 60.0).sin()
}

/// The median and the 95th percentile of the frames' times, milliseconds.
fn measure(mut run: impl FnMut(usize)) -> (f64, f64) {
    let mut frame = 0;
    for _ in 0..WARMUP_FRAMES {
        run(frame);
        frame += 1;
    }
    let mut times: Vec<f64> = (0..REPEATS * FRAMES)
        .map(|_| {
            let start = Instant::now();
            run(frame);
            frame += 1;
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[times.len() * 95 / 100])
}

fn file(name: &str) -> export::ClothFile {
    let bytes = std::fs::read(fixtures().join(name)).unwrap();
    export::read(&Gltf::from_slice_without_validation(&bytes).unwrap()).unwrap().unwrap()
}

/// A rotation about +y by `angle` radians and a move along x, as a skinning matrix.
fn turned(angle: f32, x: f32) -> Skinning {
    let (s, c) = angle.sin_cos();
    [[c, 0.0, s, x], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0]]
}

/// The stack's figure and the bones' figure: the bones are fit on the state the stack's motion leaves.
fn stack_ms(
    cloths: Vec<export::FileCloth>,
    surface: Option<export::SkinSurface>,
) -> ((f64, f64), (f64, f64)) {
    let count = cloths.len();
    let mut stack = ClothStack::new(cloths, surface).unwrap();
    let still: Skinning = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let mut mats = vec![[still; JOINTS]; count];
    let joints = vec![JOINTS; count];
    {
        let r: Vec<&[Skinning]> = mats.iter().map(|m| m.as_slice()).collect();
        stack.place(&r, &joints).unwrap();
    }
    let stepped = measure(|frame| {
        for m in mats.iter_mut() {
            for (joint, matrix) in m.iter_mut().enumerate() {
                *matrix = turned(if joint % 2 == 1 { 0.2 * sway(frame) } else { 0.0 }, sway(frame));
            }
        }
        let r: Vec<&[Skinning]> = mats.iter().map(|m| m.as_slice()).collect();
        stack.step(&r, &joints, 8).unwrap();
        black_box(&stack);
    });
    let fitted = measure(|_| {
        for layer in stack.layers() {
            let bones = &layer.cloth.bones;
            for g in 0..bones.len() {
                black_box(bones.skinning(g, &layer.state.x, [0.0; 3]));
            }
        }
    });
    (stepped, fitted)
}

/// What the measured app runs.
#[derive(Clone, Copy, PartialEq)]
enum Run {
    /// No cloth plugin: the scene and Bevy's own systems.
    Bare,
    /// The plugin.
    Plugin,
    /// The plugin with `ClothSystems::Drive` never run: the bones stay at bind.
    Undriven,
}

fn app(file: &str, run: Run) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin { file_path: fixtures().to_string_lossy().into_owned(), ..Default::default() },
        MeshPlugin,
        ImagePlugin::default(),
        bevy::gltf::GltfPlugin::default(),
        WorldSerializationPlugin,
    ))
    .insert_resource(CompressedImageFormatSupport(CompressedImageFormats::NONE))
    .insert_resource(ModelFile(file.to_owned()))
    .insert_resource(Copies(1))
    .add_systems(
        Startup,
        |mut commands: bevy::ecs::prelude::Commands,
         assets: bevy::ecs::prelude::Res<bevy::asset::AssetServer>,
         file: bevy::ecs::prelude::Res<ModelFile>| {
            commands.spawn(WorldAssetRoot(
                assets.load(bevy::gltf::GltfAssetLabel::Scene(0).from_asset(file.0.clone())),
            ));
        },
    );
    if run != Run::Bare {
        app.add_plugins(ClothPlugin { timestep: ClothTimestep::Fixed(STEP_S) });
    }
    if run == Run::Undriven {
        app.configure_sets(PostUpdate, ClothSystems::Drive.run_if(|| false));
    }
    app.finish();
    app.cleanup();
    app
}

fn frame_ms(file: &str, run: Run) -> (f64, f64) {
    let mut app = app(file, run);
    let loaded = update_until(&mut app, |app| {
        if run != Run::Bare {
            runtimes(app) == 1
        } else {
            app.world_mut()
                .query_filtered::<Entity, With<bevy::mesh::skinning::SkinnedMesh>>()
                .iter(app.world())
                .next()
                .is_some()
        }
    });
    assert!(loaded, "{file} never loaded");
    let top =
        app.world_mut().query_filtered::<Entity, With<WorldAssetRoot>>().iter(app.world()).next().unwrap();
    let measured = measure(|frame| {
        app.world_mut().get_mut::<Transform>(top).unwrap().translation.x = sway(frame);
        app.update();
    });
    if run != Run::Bare {
        assert!(
            app.world_mut().query::<&ClothRuntime>().iter(app.world()).next().unwrap().failure().is_none()
        );
    }
    measured
}

fn main() {
    println!("{:<34} {:>12} {:>12}", "per character, per 60 Hz frame", "median ms", "p95 ms");
    let skirt_cape = file("skirt_cape.glb");
    let cape = file("cape.glb");
    let traveller = file("traveller.glb");
    let particles = |cloths: &[export::FileCloth]| cloths.iter().map(|c| c.rig.rest.len()).sum::<usize>();
    let rows = [
        (format!("stack: cape ({} particles)", particles(&cape.cloths)), &cape.cloths[..], &cape.surface),
        (
            format!("stack: skirt ({})", particles(&skirt_cape.cloths[..1])),
            &skirt_cape.cloths[..1],
            &skirt_cape.surface,
        ),
        (
            format!("stack: skirt + cape ({})", particles(&skirt_cape.cloths)),
            &skirt_cape.cloths[..],
            &skirt_cape.surface,
        ),
        (
            format!("stack: traveller cape ({})", particles(&traveller.cloths)),
            &traveller.cloths[..],
            &traveller.surface,
        ),
    ];
    for (name, cloths, surface) in rows {
        let bones: usize = cloths.iter().map(|c| c.bones.len()).sum();
        let skin_rows: usize = cloths.iter().map(|c| c.backstop.as_ref().map_or(0, |b| b.rows.len())).sum();
        let free = |c: &export::FileCloth| c.rig.inverse_mass.iter().filter(|&&w| w > 0.0).count();
        let pairs: usize = cloths.iter().map(|c| c.rig.capsule_radius_a_m.len() * free(c)).sum();
        let (vertices, triangles) =
            surface.as_ref().map_or((0, 0), |s| (s.position.len(), s.triangles.len()));
        let ((median, p95), (fit_median, fit_p95)) = stack_ms(cloths.to_vec(), surface.clone());
        println!("{name:<34} {median:>12.3} {p95:>12.3}");
        println!(
            "  skin rows {skin_rows}, surface {vertices} vertices / {triangles} triangles, capsule-particle pairs {pairs}"
        );
        let fit = format!("  bones: {bones}");
        println!("{fit:<34} {fit_median:>12.3} {fit_p95:>12.3}");
    }
    for (name, glb) in
        [("cape", "cape.glb"), ("skirt + cape", "skirt_cape.glb"), ("traveller", "traveller.glb")]
    {
        let (with_m, with_p) = frame_ms(glb, Run::Plugin);
        let (base_m, base_p) = frame_ms(glb, Run::Bare);
        let (still_m, still_p) = frame_ms(glb, Run::Undriven);
        let row = |what: &str, median: f64, p95: f64| {
            println!("{:<34} {median:>12.3} {p95:>12.3}", format!("frame: {name}, {what}"));
        };
        row("plugin", with_m, with_p);
        row("no plugin", base_m, base_p);
        row("plugin adds", with_m - base_m, with_p - base_p);
        row("plugin, no Drive", still_m, still_p);
        row("Drive adds", with_m - still_m, with_p - still_p);
    }
}
