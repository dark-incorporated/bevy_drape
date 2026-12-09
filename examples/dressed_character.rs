//! A golem character in a Bevy game: load the dressed GLB, add `ClothPlugin`, play one of golem's clips.
//!
//! This is the example the README's "Use a golem character in your game" follows, step by step: the file is a whole
//! program, so a fresh project can take it as its `src/main.rs`. The game's part is the first half (`main`, `setup`,
//! `play_clip`, `frame_camera`); the second half, `capture`, is an optional headless mode that renders frames of the
//! clip and measures how far the garments' hems move, which is how the cloth is shown to move without a person watching.
//!
//! ```text
//! # a window, the clip looping (feature `window`: the winit backend)
//! cargo run --release --features window --example dressed_character -- glb=walk.glb clip=walk
//!
//! # headless: PNG frames and hem_cloth.json in /tmp/frames (feature `render`; needs a GPU, Metal on a Mac, Vulkan elsewhere)
//! cargo run --release --features render --example dressed_character -- glb=walk.glb out=/tmp/frames
//! ```
//!
//! Arguments (`key=value`):
//!
//! | Key | Meaning | Default |
//! |---|---|---|
//! | `glb` | the dressed file (required); its directory is the asset folder | |
//! | `clip` | the animation to play, by the name `apply_animation` or `animate_mesh` gave it; the file's names are listed when it is wrong | the file's only clip |
//! | `cloth` | `1`: `ClothPlugin` on, `0`: plain Bevy skinning, the control | `1` |
//! | `out` | headless: the directory the PNGs and `hem_cloth.json` go to. Without it a window opens | |
//! | `frames` | headless: frames recorded, one cloth frame (1/60 s) each | `240` |
//! | `every` | headless: a picture every this many frames | `30` |
//! | `warmup` | headless: frames the clip plays before the first one recorded | `120` |
//! | `yaw` | headless: the camera's azimuth in degrees from the front (+Z) | `30` |
//! | `w`, `h` | headless: the picture's size | `480`, `720` |
//! | `zoom` | how many times the skeleton's height the picture shows | `1.4` |
//! | `positions` | headless: `1` also writes `hem_positions_cloth.json`, every hem vertex at every frame | `0` |
//!
//! `hem_cloth.json` (`hem_control.json` with `cloth=0`) holds, for every garment of the file, the vertices of its hem (the ones within [`HEM_BAND_FRACTION`] of
//! the garment's height above its lowest, at the bind pose) and, for every recorded frame, how far they have moved from
//! where they stood at the bind pose, in the file's length unit, measured in the pelvis's frame so that the character's
//! own walk is not counted: a hem that a rigid skin carries with the body moves only as the legs and spine move it, and a hem
//! the cloth swings moves by more.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy::{
    animation::{
        AnimationPlayer,
        graph::{AnimationGraph, AnimationGraphHandle, AnimationNodeIndex},
    },
    app::{AppExit, ScheduleRunnerPlugin},
    camera::RenderTarget,
    gltf::{Gltf, GltfAssetLabel, GltfPlugin},
    mesh::{
        VertexAttributeValues,
        skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
    },
    prelude::*,
    render::{
        render_resource::{Extent3d, TextureFormat, TextureUsages},
        view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
    winit::WinitPlugin,
    world_serialization::WorldAssetRoot,
};
use bevy_drape::{
    ClothFaults, ClothPlugin, ClothRejected, ClothRuntime, ClothSettings, ClothTimestep, GolemAttributes,
};
use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;

/// The cloth's frame: 1/60 s, eight substeps of 1/480 s (`ClothTimestep::Fixed` of this is exactly `step_frame`).
const CLOTH_FRAME_S: f32 = 1.0 / 60.0;
/// A hem vertex is one within this fraction of its garment's height above the garment's lowest vertex at the bind pose.
/// A stated choice: a skirt's bottom ring and a cape's bottom row, a few centimetres, and nothing above them.
const HEM_BAND_FRACTION: f32 = 0.05;
/// The pelvis joint of golem's Mixamo-named skeleton, whose frame the hem is measured in.
const PELVIS_JOINT: &str = "mixamorig:Hips";
/// A garment's node is named `garment_<k>_<family>` (`dress_character`'s naming).
const GARMENT_PREFIX: &str = "garment_";
/// How many frames the app may run before it gives up waiting for the scene to load.
const FRAMES_BEFORE_TIMEOUT: u32 = 3000;
/// Frames waited after the camera moves, so its `GlobalTransform` is the new one.
const FRAMES_AFTER_CAMERA: u32 = 2;
/// Frames the app keeps running after the last picture is saved, so the file is on disk before the exit.
const FRAMES_AFTER_SAVE: u32 = 5;
/// The camera's vertical field of view, degrees.
const FOV_DEG: f32 = 30.0;

/// What the command line asked for.
#[derive(Resource, Clone, Debug)]
struct Cfg {
    glb: String,
    clip: Option<String>,
    cloth: bool,
    out: Option<String>,
    frames: u32,
    every: u32,
    warmup: u32,
    yaw: f32,
    w: u32,
    h: u32,
    zoom: f32,
    positions: bool,
}

impl Cfg {
    fn parse() -> Result<Cfg, String> {
        let mut c = Cfg {
            glb: String::new(),
            clip: None,
            cloth: true,
            out: None,
            frames: 240,
            every: 30,
            warmup: 120,
            yaw: 30.0,
            w: 480,
            h: 720,
            zoom: 1.4,
            positions: false,
        };
        for a in std::env::args().skip(1) {
            let (k, v) = a.split_once('=').ok_or_else(|| format!("argument {a:?} is not key=value"))?;
            let f = || v.parse::<f32>().map_err(|_| format!("{k}={v}: not a number"));
            let flag = || match v {
                "0" => Ok(false),
                "1" => Ok(true),
                _ => Err(format!("{k}={v}: not 0 or 1")),
            };
            match k {
                "glb" => c.glb = v.into(),
                "clip" => c.clip = Some(v.into()),
                "cloth" => c.cloth = flag()?,
                "out" => c.out = Some(v.into()),
                "frames" => c.frames = f()? as u32,
                "every" => c.every = f()? as u32,
                "warmup" => c.warmup = f()? as u32,
                "yaw" => c.yaw = f()?,
                "w" => c.w = f()? as u32,
                "h" => c.h = f()? as u32,
                "zoom" => c.zoom = f()?,
                "positions" => c.positions = flag()?,
                _ => return Err(format!("unknown argument {k}")),
            }
        }
        if c.glb.is_empty() {
            return Err("glb=<the dressed file> is required".into());
        }
        if c.every == 0 || c.frames == 0 {
            return Err("frames and every must be at least 1".into());
        }
        Ok(c)
    }
}

fn main() {
    let cfg = match Cfg::parse() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("dressed_character: {e}");
            std::process::exit(2);
        }
    };
    let path = Path::new(&cfg.glb);
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let dir = std::fs::canonicalize(dir).expect("the glb's directory");
    let name = path.file_name().expect("a file name").to_string_lossy().into_owned();
    let headless = cfg.out.is_some();
    let cloth = cfg.cloth;

    let mut app = App::new();
    app.insert_resource(Character { file: name, gltf: Handle::default() })
        .insert_resource(ClearColor(Color::srgb_u8(46, 48, 54)));
    // Step 1: the plugins. `GltfPlugin` is given golem's vertex attribute, and `ClothPlugin` reads the cloth out of the file.
    let plugins = DefaultPlugins
        .set(AssetPlugin { file_path: dir.to_string_lossy().into_owned(), ..default() })
        .set(GltfPlugin::default().with_golem_attributes());
    if headless {
        // No window: the app draws into an image, and a fixed 1/60 s a frame makes the run repeat exactly.
        app.add_plugins(
            plugins
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .disable::<WinitPlugin>(),
        )
        .add_plugins(ScheduleRunnerPlugin::run_loop(Duration::from_millis(8)))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(CLOTH_FRAME_S)));
    } else {
        app.add_plugins(plugins);
    }
    if cloth {
        let timestep = if headless { ClothTimestep::Fixed(CLOTH_FRAME_S) } else { ClothTimestep::Delta };
        app.add_plugins(ClothPlugin { timestep });
    }
    app.insert_resource(cfg)
        .init_resource::<Framing>()
        .add_systems(Startup, setup)
        .add_systems(Update, (play_clip, frame_camera).chain());
    if headless {
        app.init_resource::<Capture>().add_systems(Update, capture.after(frame_camera));
    }
    app.run();
}

/// The file the game plays, and its `Gltf` (the clips, by name).
#[derive(Resource)]
struct Character {
    file: String,
    gltf: Handle<Gltf>,
}

/// Step 2: load the file and spawn its scene; the camera and a light so there is something to see.
fn setup(
    mut commands: Commands,
    cfg: Res<Cfg>,
    mut character: ResMut<Character>,
    asset_server: Res<AssetServer>,
    mut images: ResMut<Assets<Image>>,
) {
    character.gltf = asset_server.load(character.file.clone());
    commands.spawn(WorldAssetRoot(
        asset_server.load(GltfAssetLabel::Scene(0).from_asset(character.file.clone())),
    ));

    let mut camera = commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: FOV_DEG.to_radians(),
            near: 0.05,
            far: 50.0,
            ..default()
        }),
        Transform::from_xyz(0.0, 1.0, 5.0),
    ));
    if cfg.out.is_some() {
        let mut target = Image::new_target_texture(cfg.w, cfg.h, TextureFormat::Rgba8UnormSrgb, None);
        target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        target.texture_descriptor.size = Extent3d { width: cfg.w, height: cfg.h, depth_or_array_layers: 1 };
        let target = images.add(target);
        camera.insert(RenderTarget::Image(target.clone().into()));
        commands.insert_resource(CaptureTarget(target));
    }
    commands.insert_resource(GlobalAmbientLight { color: Color::WHITE, brightness: 150.0, ..default() });
    // The sun stands where the camera does, a little to its side and above, so every `yaw` is lit from the front.
    let sun = Quat::from_rotation_y(cfg.yaw.to_radians()) * Vec3::new(2.0, 3.5, 4.0);
    commands.spawn((
        DirectionalLight { illuminance: 8000.0, shadow_maps_enabled: false, ..default() },
        Transform::from_translation(sun).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

/// Step 3: play a clip. The scene's `AnimationPlayer` (Bevy puts one on a glTF scene that has animations) is given a
/// graph of the clip and told to loop it. The cloth needs nothing from you: `ClothPlugin` follows the skeleton the
/// player moves and drives the garment bones.
fn play_clip(
    mut commands: Commands,
    cfg: Res<Cfg>,
    character: Res<Character>,
    gltfs: Res<Assets<Gltf>>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut players: Query<(Entity, &mut AnimationPlayer), Without<AnimationGraphHandle>>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(gltf) = gltfs.get(&character.gltf) else { return };
    for (entity, mut player) in &mut players {
        let mut names: Vec<&str> = gltf.named_animations.keys().map(|n| &**n).collect();
        names.sort_unstable();
        let clip = match &cfg.clip {
            Some(name) => gltf.named_animations.get(name.as_str()),
            None if names.len() == 1 => gltf.named_animations.get(names[0]),
            None => None,
        };
        let Some(clip) = clip else {
            eprintln!(
                "dressed_character: {}: no clip {:?}; the file's clips are {names:?}",
                cfg.glb, cfg.clip
            );
            exit.write(AppExit::error());
            return;
        };
        println!("CLIP clips={names:?}");
        let (graph, node) = AnimationGraph::from_clip(clip.clone());
        commands.entity(entity).insert(AnimationGraphHandle(graphs.add(graph)));
        player.play(node).repeat();
        commands.insert_resource(Playing(node));
    }
}

/// The graph node of the clip that is playing.
#[derive(Resource)]
struct Playing(AnimationNodeIndex);

/// Where the camera stands, once the skeleton is in the world.
#[derive(Resource, Default)]
struct Framing {
    done: bool,
    centre: Vec3,
    height: f32,
}

/// Puts the camera where it sees the whole skeleton, from `yaw` degrees round from the front, once the joints have
/// their world transforms.
fn frame_camera(
    cfg: Res<Cfg>,
    mut framing: ResMut<Framing>,
    skins: Query<&SkinnedMesh>,
    globals: Query<&GlobalTransform>,
    mut cameras: Query<&mut Transform, With<Camera3d>>,
) {
    if framing.done {
        return;
    }
    let (mut lo, mut hi, mut joints) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), 0);
    for skin in &skins {
        for joint in &skin.joints {
            if let Ok(g) = globals.get(*joint) {
                lo = lo.min(g.translation());
                hi = hi.max(g.translation());
                joints += 1;
            }
        }
    }
    // The joints need a propagated `GlobalTransform`: wait until they are not all at one point.
    if joints == 0 || (hi - lo).length() < 0.1 {
        return;
    }
    framing.height = hi.y - lo.y;
    framing.centre = (lo + hi) * 0.5;
    let distance = framing.height * cfg.zoom * 0.5 / (FOV_DEG.to_radians() * 0.5).tan();
    let eye = framing.centre + Quat::from_rotation_y(cfg.yaw.to_radians()) * Vec3::new(0.0, 0.0, distance);
    for mut camera in &mut cameras {
        *camera = Transform::from_translation(eye).looking_at(framing.centre, Vec3::Y);
    }
    framing.done = true;
    println!("CAMERA centre={:?} skeleton_height={:.3}", framing.centre, framing.height);
}

// ---- The headless mode: pictures, and how far the hems move. ----

#[derive(Resource)]
struct CaptureTarget(Handle<Image>);

/// A garment's hem, ready to be measured every frame.
struct Hem {
    name: String,
    /// The garment's skin joints and their inverse bind matrices.
    joints: Vec<Entity>,
    ibms: Vec<Mat4>,
    /// Each hem vertex: its bind position, its four joints and weights.
    vertices: Vec<(Vec3, [u16; 4], [f32; 4])>,
    /// Each hem vertex at the bind pose, in the pelvis's frame.
    rest: Vec<Vec3>,
    /// Where the hem was, in the pelvis's frame, on every recorded frame.
    frames: Vec<Vec<Vec3>>,
}

#[derive(Default)]
enum Phase {
    /// Waiting for the scene, the cloth and the clip.
    #[default]
    Loading,
    /// The clip plays, nothing recorded; this many frames to go.
    Warmup(u32),
    /// Recording: the frame about to be recorded.
    Recording(u32),
    /// A picture is wanted at this frame, the world held still until it is on disk.
    Picture { frame: u32, requested: bool },
    /// Everything written; frames left before the exit.
    Finished(u32),
}

#[derive(Resource, Default)]
struct Capture {
    phase: Phase,
    frames_seen: u32,
    after_camera: u32,
    saved: bool,
    pelvis: Option<Entity>,
    hems: Vec<Hem>,
    /// The clip's time at each recorded frame, seconds.
    clip_s: Vec<f32>,
}

/// The hem of every garment, found from the world: its mesh, its skin and its vertices near the bottom.
fn find_hems(
    meshes: &Assets<Mesh>,
    ibms: &Assets<SkinnedMeshInverseBindposes>,
    garments: &Query<(&Name, &Mesh3d, &SkinnedMesh)>,
    pelvis: Entity,
) -> Result<Vec<Hem>, String> {
    let mut hems = Vec::new();
    for (name, mesh, skin) in garments.iter().filter(|(n, ..)| n.as_str().starts_with(GARMENT_PREFIX)) {
        let mesh = meshes.get(&mesh.0).ok_or_else(|| format!("{name}: its mesh is not loaded"))?;
        let (
            Some(VertexAttributeValues::Float32x3(p)),
            Some(VertexAttributeValues::Uint16x4(j)),
            Some(VertexAttributeValues::Float32x4(w)),
        ) = (
            mesh.attribute(Mesh::ATTRIBUTE_POSITION),
            mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX),
            mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT),
        )
        else {
            return Err(format!("{name}: no POSITION, JOINTS_0 and WEIGHTS_0 (a garment is skinned)"));
        };
        let ibm = ibms
            .get(&skin.inverse_bindposes)
            .ok_or_else(|| format!("{name}: its inverse bind matrices are not loaded"))?;
        let ibms_of: Vec<Mat4> = ibm.iter().copied().collect();
        let at = skin
            .joints
            .iter()
            .position(|e| *e == pelvis)
            .ok_or_else(|| format!("{name}: its skin lacks {PELVIS_JOINT}"))?;
        let (low, high) = p.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v[1]), hi.max(v[1])));
        let band = low + HEM_BAND_FRACTION * (high - low);
        let vertices: Vec<(Vec3, [u16; 4], [f32; 4])> = p
            .iter()
            .zip(j.iter().zip(w))
            .filter(|(v, _)| v[1] <= band)
            .map(|(v, (j, w))| (Vec3::from_array(*v), *j, *w))
            .collect();
        if vertices.is_empty() {
            return Err(format!("{name}: no vertex within the hem band"));
        }
        let rest = vertices.iter().map(|(v, ..)| ibms_of[at].transform_point3(*v)).collect();
        println!("HEM {name} vertices={} band_up_to_y={band:.4}", vertices.len());
        hems.push(Hem {
            name: name.to_string(),
            joints: skin.joints.clone(),
            ibms: ibms_of,
            vertices,
            rest,
            frames: Vec::new(),
        });
    }
    if hems.is_empty() {
        return Err(format!("no node named {GARMENT_PREFIX}*: this is not a dressed file"));
    }
    Ok(hems)
}

/// Where each hem vertex is now, in the pelvis's frame, skinned as the shader skins it (each joint's `GlobalTransform`
/// times its inverse bind matrix, blended by the vertex's weights).
fn hem_now(hem: &Hem, globals: &Query<&GlobalTransform>, pelvis_inverse: Mat4) -> Vec<Vec3> {
    let drawing: Vec<Mat4> = hem
        .joints
        .iter()
        .zip(&hem.ibms)
        .map(|(j, ibm)| globals.get(*j).unwrap().to_matrix() * *ibm)
        .collect();
    hem.vertices
        .iter()
        .map(|(v, j, w)| {
            let world: Vec3 = (0..4).map(|k| w[k] * drawing[j[k] as usize].transform_point3(*v)).sum();
            pelvis_inverse.transform_point3(world)
        })
        .collect()
}

/// The assets the capture reads: meshes, their inverse bind matrices, materials and images.
type Assets4<'w> = (
    Res<'w, Assets<Mesh>>,
    Res<'w, Assets<SkinnedMeshInverseBindposes>>,
    Res<'w, Assets<StandardMaterial>>,
    Res<'w, Assets<Image>>,
);

#[allow(clippy::too_many_arguments)]
fn capture(
    mut commands: Commands,
    cfg: Res<Cfg>,
    framing: Res<Framing>,
    playing: Option<Res<Playing>>,
    target: Res<CaptureTarget>,
    mut cap: ResMut<Capture>,
    (meshes, ibms, materials, images): Assets4,
    standard: Query<&MeshMaterial3d<StandardMaterial>>,
    garments: Query<(&Name, &Mesh3d, &SkinnedMesh)>,
    named: Query<(Entity, &Name)>,
    globals: Query<&GlobalTransform>,
    (runtimes, rejected): (Query<&ClothRuntime>, Query<&ClothRejected>),
    faults: Option<Res<ClothFaults>>,
    mut settings: Option<ResMut<ClothSettings>>,
    mut players: Query<&mut AnimationPlayer>,
    mut exit: MessageWriter<AppExit>,
) {
    cap.frames_seen += 1;
    if cap.frames_seen > FRAMES_BEFORE_TIMEOUT {
        eprintln!("dressed_character: gave up waiting for the scene, the clip or the cloth");
        exit.write(AppExit::error());
        return;
    }
    if let Some(why) = rejected.iter().next() {
        eprintln!("dressed_character: the cloth was refused: {}", why.0);
        exit.write(AppExit::error());
        return;
    }
    if let Some(fault) = faults.as_ref().and_then(|f| f.all().into_iter().next()) {
        eprintln!(
            "dressed_character: {}: cloth {}: {}: {}",
            fault.path, fault.cloth, fault.rule, fault.detail
        );
        exit.write(AppExit::error());
        return;
    }
    let out = cfg.out.clone().expect("the headless mode has an output directory");
    let phase = std::mem::take(&mut cap.phase);
    cap.phase = match phase {
        Phase::Loading => {
            let materials_ready = standard.iter().all(|m| {
                materials.get(&m.0).is_some_and(|sm| {
                    [&sm.base_color_texture, &sm.normal_map_texture]
                        .into_iter()
                        .flatten()
                        .all(|t| images.get(t).is_some())
                })
            });
            let cloth_ready = !cfg.cloth || runtimes.iter().next().is_some();
            let Some((pelvis, _)) = named.iter().find(|(_, n)| n.as_str() == PELVIS_JOINT) else {
                return;
            };
            if playing.is_none()
                || !framing.done
                || !materials_ready
                || !cloth_ready
                || standard.iter().next().is_none()
            {
                return;
            }
            match find_hems(&meshes, &ibms, &garments, pelvis) {
                Ok(hems) => {
                    cap.pelvis = Some(pelvis);
                    cap.hems = hems;
                    std::fs::create_dir_all(&out).expect("the output directory");
                    Phase::Warmup(cfg.warmup)
                }
                Err(why) => {
                    eprintln!("dressed_character: {why}");
                    exit.write(AppExit::error());
                    Phase::Loading
                }
            }
        }
        Phase::Warmup(0) => Phase::Recording(0),
        Phase::Warmup(left) => Phase::Warmup(left - 1),
        Phase::Recording(frame) => {
            let pelvis_inverse = globals.get(cap.pelvis.unwrap()).unwrap().to_matrix().inverse();
            for i in 0..cap.hems.len() {
                let now = hem_now(&cap.hems[i], &globals, pelvis_inverse);
                cap.hems[i].frames.push(now);
            }
            let clip_s = playing
                .as_ref()
                .and_then(|p| players.iter().next().and_then(|pl| pl.animation(p.0).map(|a| a.seek_time())))
                .unwrap_or(0.0);
            cap.clip_s.push(clip_s);
            if frame % cfg.every == 0 {
                // Hold the world still while the picture is taken, so it is this frame's and no other's.
                if let Some(s) = settings.as_mut() {
                    s.timestep = ClothTimestep::Fixed(0.0);
                }
                for mut player in &mut players {
                    player.pause_all();
                }
                cap.after_camera = 0;
                Phase::Picture { frame, requested: false }
            } else if frame + 1 >= cfg.frames {
                write_report(&cfg, &out, &cap);
                Phase::Finished(FRAMES_AFTER_SAVE)
            } else {
                Phase::Recording(frame + 1)
            }
        }
        Phase::Picture { frame, requested } => {
            cap.after_camera += 1;
            if !requested && cap.after_camera > FRAMES_AFTER_CAMERA {
                cap.saved = false;
                let path = format!("{out}/{}_{frame:04}.png", if cfg.cloth { "cloth" } else { "control" });
                println!("SHOT {path}");
                commands
                    .spawn(Screenshot::image(target.0.clone()))
                    .observe(save_to_disk(path))
                    .observe(|_: On<ScreenshotCaptured>, mut cap: ResMut<Capture>| cap.saved = true);
                Phase::Picture { frame, requested: true }
            } else if requested && cap.saved {
                if let Some(s) = settings.as_mut() {
                    s.timestep = ClothTimestep::Fixed(CLOTH_FRAME_S);
                }
                for mut player in &mut players {
                    player.resume_all();
                }
                if frame + 1 >= cfg.frames {
                    write_report(&cfg, &out, &cap);
                    Phase::Finished(FRAMES_AFTER_SAVE)
                } else {
                    Phase::Recording(frame + 1)
                }
            } else {
                Phase::Picture { frame, requested }
            }
        }
        Phase::Finished(0) => {
            if let Some(runtime) = runtimes.iter().next() {
                println!("CLOTH substeps={} failure={:?}", runtime.substeps(), runtime.failure());
            }
            exit.write(AppExit::Success);
            Phase::Finished(0)
        }
        Phase::Finished(left) => Phase::Finished(left - 1),
    };
}

/// `hem_<tag>.json`: for each garment, how far its hem vertices have moved from the bind pose, per recorded frame (mean and
/// largest, file units, in the pelvis's frame). With `positions=1`, `hem_positions_<tag>.json`: every hem vertex at every
/// recorded frame, in the pelvis's frame, and at the bind pose.
fn write_report(cfg: &Cfg, out: &str, cap: &Capture) {
    let tag = if cfg.cloth { "cloth" } else { "control" };
    let mut json = String::new();
    write!(json, "{{\"file\":{:?},\"cloth\":{},\"unit\":\"the file's length unit\",", cfg.glb, cfg.cloth)
        .unwrap();
    write!(json, "\"frame_s\":{CLOTH_FRAME_S},\"clip_s\":{:?},\"garments\":{{", cap.clip_s).unwrap();
    let mut all = String::new();
    for (g, hem) in cap.hems.iter().enumerate() {
        let (mut mean, mut max) = (Vec::new(), Vec::new());
        for frame in &hem.frames {
            let d: Vec<f32> = frame.iter().zip(&hem.rest).map(|(a, b)| a.distance(*b)).collect();
            mean.push(d.iter().sum::<f32>() / d.len() as f32);
            max.push(d.iter().copied().fold(0.0, f32::max));
        }
        let comma = if g == 0 { "" } else { "," };
        write!(
            json,
            "{comma}{:?}:{{\"hem_vertices\":{},\"mean_from_rest\":{mean:?},\"max_from_rest\":{max:?}}}",
            hem.name,
            hem.vertices.len()
        )
        .unwrap();
        let rest: Vec<[f32; 3]> = hem.rest.iter().map(|v| v.to_array()).collect();
        let frames: Vec<Vec<[f32; 3]>> =
            hem.frames.iter().map(|f| f.iter().map(|v| v.to_array()).collect()).collect();
        write!(all, "{comma}{:?}:{{\"rest\":{rest:?},\"frames\":{frames:?}}}", hem.name).unwrap();
    }
    json.push_str("}}");
    std::fs::write(format!("{out}/hem_{tag}.json"), json).expect("hem.json");
    if cfg.positions {
        std::fs::write(format!("{out}/hem_positions_{tag}.json"), format!("{{{all}}}"))
            .expect("hem_positions.json");
    }
    println!("REPORT {out}/hem_{tag}.json");
}
