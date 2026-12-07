//! Draws a dressed GLB on the GPU, headless, with the cloth plugin on or off, at two poses of one animated joint.
//!
//! It is the render check of the garment bones: Bevy must draw a garment that its own GPU skinning moves, with each
//! garment bone's `Transform` written by the plugin from the cloth every frame. It is not a
//! test and no CI job runs it (it needs a GPU: Metal on a Mac, Vulkan elsewhere). `examples/render_compare.py`
//! judges what it writes, and the crate README says how the two are run.
//!
//! ```text
//! cargo run --release --features render --example render -- \
//!     glb=tests/fixtures/skirt_cape.glb out=/tmp/frames tag=on_shaded plugin=1 \
//!     bone=mixamorig:Spine axis=y deg=50 yaws=30,150
//! ```
//!
//! Arguments (`key=value`):
//!
//! | Key | Meaning | Default |
//! |---|---|---|
//! | `glb` | the file to draw (required) | |
//! | `out` | the directory the PNGs go to (required) | |
//! | `tag` | the file-name prefix of this run (required) | |
//! | `plugin` | `1`: `ClothPlugin` on, `0`: plain Bevy skinning, the control | `1` |
//! | `mask` | `1`: garments white and everything else black, unlit | `0` |
//! | `bone` | the node whose local rotation is animated (required) | |
//! | `axis`, `deg` | its axis (`x`, `y` or `z`) and the angle it ends at, in degrees | `y`, `50` |
//! | `frames` | frames the animation takes, one cloth frame (1/60 s) each | `120` |
//! | `yaws` | camera azimuths in degrees from the front (+Z), one picture each | `30,150` |
//! | `settle`, `hold` | frames waited before the first pose, and after the animation before the second | `30`, `4` |
//! | `w`, `h` | the picture's size | `640`, `960` |
//! | `zoom` | how many times the joints' bounding-box height the picture shows | `1.5` |
//! | `plain` | `1`: the garments are drawn with no texture (their base-colour factor and vertex normals only), so a picture's difference is the geometry's and not a fine pattern's | `0` |
//! | `tint` | `1`: the second garment is drawn blue, so the layers can be told apart | `1` |
//!
//! It writes `<tag>_<pose>_<yaw>.png` for the pose `A` (settled, the animation at 0) and `B` (the animation done), and
//! with the plugin on a `<tag>_<pose>_<yaw>.json` that holds, for each garment, where every vertex of its mesh is on the
//! picture, in pixels, skinned as the shader skins it (each joint's `GlobalTransform` times its inverse bind matrix,
//! blended by the mesh's `JOINTS_0` and `WEIGHTS_0`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy::{
    app::{AppExit, ScheduleRunnerPlugin},
    camera::RenderTarget,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    gltf::{GltfMaterialName, GltfPlugin},
    mesh::{
        VertexAttributeValues,
        skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
    },
    prelude::*,
    render::{
        render_resource::{Extent3d, TextureFormat, TextureUsages},
        view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    },
    window::ExitCondition,
    world_serialization::WorldAssetRoot,
};
use bevy_drape::{ClothPlugin, ClothRuntime, ClothTimestep, GolemAttributes};
use std::collections::VecDeque;
use std::time::Duration;

/// How many frames the app may run before it gives up waiting for the scene.
const FRAMES_BEFORE_TIMEOUT: u32 = 3000;
/// Frames waited after the camera moves, so its `GlobalTransform` is the new one.
const FRAMES_AFTER_CAMERA: u32 = 2;
/// Frames the app keeps running after the last picture is saved, so the file is on disk before the exit.
const FRAMES_AFTER_SAVE: u32 = 5;
/// The cloth's frame: 1/60 s, eight substeps.
const CLOTH_FRAME_S: f32 = 1.0 / 60.0;

#[derive(Resource, Clone, Debug)]
struct Cfg {
    glb: String,
    out: String,
    tag: String,
    plugin: bool,
    mask: bool,
    bone: String,
    axis: Vec3,
    deg: f32,
    frames: u32,
    yaws: Vec<f32>,
    settle: u32,
    hold: u32,
    w: u32,
    h: u32,
    zoom: f32,
    plain: bool,
    tint: bool,
}

impl Cfg {
    fn parse() -> Result<Cfg, String> {
        let mut c = Cfg {
            glb: String::new(),
            out: String::new(),
            tag: String::new(),
            plugin: true,
            mask: false,
            bone: String::new(),
            axis: Vec3::Y,
            deg: 50.0,
            frames: 120,
            yaws: vec![30.0, 150.0],
            settle: 30,
            hold: 4,
            w: 640,
            h: 960,
            zoom: 1.5,
            plain: false,
            tint: true,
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
                "out" => c.out = v.into(),
                "tag" => c.tag = v.into(),
                "plugin" => c.plugin = flag()?,
                "mask" => c.mask = flag()?,
                "bone" => c.bone = v.into(),
                "axis" => {
                    c.axis = match v {
                        "x" => Vec3::X,
                        "y" => Vec3::Y,
                        "z" => Vec3::Z,
                        _ => return Err(format!("axis={v}: x, y or z")),
                    }
                }
                "deg" => c.deg = f()?,
                "frames" => c.frames = f()? as u32,
                "yaws" => {
                    c.yaws = v
                        .split(',')
                        .map(|y| y.parse::<f32>().map_err(|_| format!("yaws={v}: not numbers")))
                        .collect::<Result<_, _>>()?
                }
                "settle" => c.settle = f()? as u32,
                "hold" => c.hold = f()? as u32,
                "w" => c.w = f()? as u32,
                "h" => c.h = f()? as u32,
                "zoom" => c.zoom = f()?,
                "plain" => c.plain = flag()?,
                "tint" => c.tint = flag()?,
                _ => return Err(format!("unknown argument {k}")),
            }
        }
        for (name, empty) in [("glb", c.glb.is_empty()), ("out", c.out.is_empty()), ("tag", c.tag.is_empty())]
        {
            if empty {
                return Err(format!("{name}=... is required"));
            }
        }
        if c.bone.is_empty() {
            return Err("bone=<node name> is required".into());
        }
        Ok(c)
    }
}

fn main() {
    let cfg = match Cfg::parse() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("render: {e}");
            std::process::exit(2);
        }
    };
    let path = std::path::Path::new(&cfg.glb);
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let dir = std::fs::canonicalize(dir).expect("the glb's directory");
    let name = path.file_name().expect("a file name").to_string_lossy().into_owned();
    std::fs::create_dir_all(&cfg.out).expect("the output directory");
    let plugin = cfg.plugin;
    let mut app = App::new();
    app.insert_resource(cfg)
        .insert_resource(ModelName(name))
        .insert_resource(ClearColor(Color::srgb_u8(46, 48, 54)))
        .add_plugins(
            DefaultPlugins
                .set(AssetPlugin { file_path: dir.to_string_lossy().into_owned(), ..default() })
                .set(GltfPlugin::default().with_golem_attributes())
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                }),
        );
    if plugin {
        app.add_plugins(ClothPlugin { timestep: ClothTimestep::Fixed(CLOTH_FRAME_S) });
    }
    app.add_plugins(ScheduleRunnerPlugin::run_loop(Duration::from_millis(8)))
        .init_resource::<State>()
        .add_systems(Startup, setup)
        .add_systems(Update, drive)
        .run();
}

#[derive(Resource)]
struct ModelName(String);

/// What the script does next.
#[derive(Debug, Clone)]
enum Job {
    /// Wait this many frames.
    Wait(u32),
    /// Put the camera at this azimuth.
    Camera(f32),
    /// Take the picture named `<pose>_<yaw>`.
    Shot(String),
    /// Turn the bone one step towards its end; this many steps in all, and the one this is.
    Animate { of: u32, step: u32 },
    /// Leave once the file is on disk.
    Exit,
}

#[derive(Resource, Default)]
struct State {
    target: Handle<Image>,
    cam: Option<Entity>,
    bone: Option<Entity>,
    rest_rotation: Quat,
    centre: Vec3,
    dist: f32,
    yaw: f32,
    applied: bool,
    jobs: VecDeque<Job>,
    /// Frames left in a `Wait`.
    waited: u32,
    requested: bool,
    saved: bool,
    frames: u32,
    after_save: u32,
}

fn setup(
    mut commands: Commands,
    cfg: Res<Cfg>,
    model: Res<ModelName>,
    asset_server: Res<AssetServer>,
    mut images: ResMut<Assets<Image>>,
    mut st: ResMut<State>,
) {
    let mut target = Image::new_target_texture(cfg.w, cfg.h, TextureFormat::Rgba8UnormSrgb, None);
    target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    target.texture_descriptor.size = Extent3d { width: cfg.w, height: cfg.h, depth_or_array_layers: 1 };
    let target = images.add(target);
    st.target = target.clone();

    // A mask is read for its values: no tone mapper, no dither, no multisampling.
    let (tonemapping, dither, msaa) = if cfg.mask {
        (Tonemapping::None, DebandDither::Disabled, Msaa::Off)
    } else {
        (Tonemapping::TonyMcMapface, DebandDither::Enabled, Msaa::Sample4)
    };
    let cam = commands
        .spawn((
            Camera3d::default(),
            RenderTarget::Image(target.into()),
            Projection::Perspective(PerspectiveProjection {
                fov: 30.0_f32.to_radians(),
                near: 0.05,
                far: 50.0,
                ..default()
            }),
            tonemapping,
            dither,
            msaa,
            Transform::from_xyz(0.0, 1.0, 5.0),
        ))
        .id();
    st.cam = Some(cam);

    if cfg.mask {
        commands.insert_resource(GlobalAmbientLight { brightness: 0.0, ..default() });
    } else {
        commands.insert_resource(GlobalAmbientLight { color: Color::WHITE, brightness: 150.0, ..default() });
        // The sun, 30 degrees round from the camera side and 35 up, as golem's look harness lights its frames.
        let (az, el) = (30.0_f32.to_radians(), 35.0_f32.to_radians());
        let dir = Vec3::new(az.sin() * el.cos(), el.sin(), az.cos() * el.cos());
        commands.spawn((
            DirectionalLight { illuminance: 8000.0, shadow_maps_enabled: false, ..default() },
            Transform::from_translation(dir * 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        ));
    }
    commands.spawn(WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(model.0.clone()))));
}

/// The garments and their inverse bind matrices, which `projection` skins with.
type Garments<'w, 's> = (
    Query<'w, 's, (&'static Name, &'static Mesh3d, &'static SkinnedMesh)>,
    Res<'w, Assets<SkinnedMeshInverseBindposes>>,
);

/// Where each vertex of each garment's mesh is on the picture, in pixels from the top left, skinned as the shader does.
fn projection(
    cameras: &Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    (garments, ibms): &Garments,
    gt_q: &Query<&GlobalTransform>,
    meshes: &Assets<Mesh>,
) -> serde_json::Value {
    let (camera, camera_at) = cameras.single().expect("one camera");
    let mut out = serde_json::Map::new();
    for (name, mesh, skin) in garments.iter().filter(|(n, ..)| n.as_str().starts_with("garment_")) {
        let Some(mesh) = meshes.get(&mesh.0) else { continue };
        let (
            Some(VertexAttributeValues::Float32x3(p)),
            Some(VertexAttributeValues::Uint16x4(joints)),
            Some(VertexAttributeValues::Float32x4(weights)),
        ) = (
            mesh.attribute(Mesh::ATTRIBUTE_POSITION),
            mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX),
            mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT),
        )
        else {
            continue;
        };
        let ibm = ibms.get(&skin.inverse_bindposes).expect("the garment's inverse bind matrices");
        let drawing: Vec<Mat4> =
            skin.joints.iter().zip(ibm.iter()).map(|(j, m)| gt_q.get(*j).unwrap().to_matrix() * *m).collect();
        let px: Vec<serde_json::Value> = p
            .iter()
            .zip(joints.iter().zip(weights))
            .map(|(v, (j, w))| {
                let at = (0..4)
                    .map(|k| w[k] * drawing[j[k] as usize].transform_point3(Vec3::from_array(*v)))
                    .sum::<Vec3>();
                match camera.world_to_viewport(camera_at, at) {
                    Ok(s) => serde_json::json!([s.x, s.y]),
                    Err(_) => serde_json::Value::Null,
                }
            })
            .collect();
        out.insert(name.as_str().to_owned(), px.into());
    }
    out.into()
}

#[allow(clippy::too_many_arguments)]
fn drive(
    mut commands: Commands,
    cfg: Res<Cfg>,
    mut st: ResMut<State>,
    meshes: Res<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    images: Res<Assets<Image>>,
    mesh_q: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>, Option<&GltfMaterialName>)>,
    skin_q: Query<&SkinnedMesh>,
    gt_q: Query<&GlobalTransform>,
    named: Query<(Entity, &Name)>,
    garments: Garments,
    cameras: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    runtime_q: Query<&ClothRuntime>,
    mut transforms: Query<&mut Transform, Without<Camera3d>>,
    mut cam_q: Query<&mut Transform, With<Camera3d>>,
    mut exit: MessageWriter<AppExit>,
) {
    st.frames += 1;
    if st.frames > FRAMES_BEFORE_TIMEOUT {
        eprintln!("TIMEOUT waiting for assets");
        exit.write(AppExit::error());
        return;
    }
    if !st.applied {
        if mesh_q.iter().count() == 0 {
            return;
        }
        let mut ready = true;
        for (m, mat, _) in mesh_q.iter() {
            if meshes.get(&m.0).is_none() {
                ready = false;
                continue;
            }
            match materials.get(&mat.0) {
                None => ready = false,
                Some(sm) => {
                    for t in [&sm.base_color_texture, &sm.normal_map_texture].into_iter().flatten() {
                        ready &= images.get(t).is_some();
                    }
                }
            }
        }
        if cfg.plugin && runtime_q.iter().count() == 0 {
            ready = false;
        }
        if !ready {
            return;
        }
        // The joints need a propagated GlobalTransform: wait until they exist and are not all at one point.
        let (mut lo, mut hi, mut joints) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), 0);
        for sk in skin_q.iter() {
            for j in &sk.joints {
                if let Ok(g) = gt_q.get(*j) {
                    lo = lo.min(g.translation());
                    hi = hi.max(g.translation());
                    joints += 1;
                }
            }
        }
        if joints == 0 || (hi - lo).length() < 0.1 {
            return;
        }
        let Some((bone, _)) = named.iter().find(|(_, n)| n.as_str() == cfg.bone) else {
            eprintln!("render: no node is named {:?}", cfg.bone);
            exit.write(AppExit::error());
            return;
        };
        st.bone = Some(bone);
        st.rest_rotation = transforms.get(bone).map(|t| t.rotation).unwrap_or(Quat::IDENTITY);

        // The materials: masks, or the second garment's tint.
        for (_, mat, name) in mesh_q.iter() {
            let garment = name.is_some_and(|n| n.0.starts_with("garment_"));
            let Some(mut sm) = materials.get_mut(&mat.0) else { continue };
            if cfg.mask {
                *sm = StandardMaterial {
                    base_color: if garment { Color::WHITE } else { Color::BLACK },
                    unlit: true,
                    double_sided: sm.double_sided,
                    cull_mode: sm.cull_mode,
                    ..default()
                };
            } else {
                if garment && cfg.plain {
                    sm.base_color_texture = None;
                    sm.normal_map_texture = None;
                }
                if cfg.tint && name.is_some_and(|n| n.0.starts_with("garment_1")) {
                    sm.base_color = Color::srgb(0.25, 0.4, 0.85);
                }
            }
        }

        let height = hi.y - lo.y;
        st.centre = Vec3::new((lo.x + hi.x) * 0.5, lo.y + 0.5 * height, (lo.z + hi.z) * 0.5);
        st.dist = height * cfg.zoom * 0.5 / (15.0_f32.to_radians()).tan();
        println!("CAMERA centre={:?} dist={:.3} joint_height={height:.3}", st.centre, st.dist);

        let mut jobs = VecDeque::from([Job::Wait(cfg.settle)]);
        for pose in ["A", "B"] {
            for yaw in &cfg.yaws {
                jobs.extend([
                    Job::Camera(*yaw),
                    Job::Wait(FRAMES_AFTER_CAMERA),
                    Job::Shot(format!("{pose}_{yaw}")),
                ]);
            }
            if pose == "A" {
                jobs.extend((1..=cfg.frames).map(|step| Job::Animate { of: cfg.frames, step }));
                jobs.push_back(Job::Wait(cfg.hold));
            }
        }
        jobs.push_back(Job::Exit);
        st.jobs = jobs;
        st.applied = true;
        return;
    }

    let Some(job) = st.jobs.front().cloned() else { return };
    match job {
        Job::Wait(n) => {
            st.waited += 1;
            if st.waited > n {
                st.waited = 0;
                st.jobs.pop_front();
            }
        }
        Job::Camera(yaw) => {
            st.yaw = yaw;
            let eye = st.centre + Quat::from_rotation_y(yaw.to_radians()) * Vec3::new(0.0, 0.0, st.dist);
            if let Some(cam) = st.cam
                && let Ok(mut t) = cam_q.get_mut(cam)
            {
                *t = Transform::from_translation(eye).looking_at(st.centre, Vec3::Y);
            }
            st.jobs.pop_front();
        }
        Job::Animate { of, step } => {
            if let Some(bone) = st.bone
                && let Ok(mut t) = transforms.get_mut(bone)
            {
                let angle = (cfg.deg * step as f32 / of as f32).to_radians();
                t.rotation = st.rest_rotation * Quat::from_axis_angle(cfg.axis, angle);
            }
            st.jobs.pop_front();
        }
        Job::Shot(name) => {
            if !st.requested {
                st.requested = true;
                st.saved = false;
                if cfg.plugin {
                    let json = serde_json::json!({
                        "size": [cfg.w, cfg.h],
                        "failure": runtime_q.iter().next().and_then(|r| r.failure().map(|f| f.to_string())),
                        "garments": projection(&cameras, &garments, &gt_q, &meshes),
                    });
                    let path = format!("{}/{}_{name}.json", cfg.out, cfg.tag);
                    std::fs::write(&path, json.to_string()).expect("the projection file");
                }
                let path = format!("{}/{}_{name}.png", cfg.out, cfg.tag);
                println!("SHOT {path}");
                commands
                    .spawn(Screenshot::image(st.target.clone()))
                    .observe(save_to_disk(path))
                    .observe(|_: On<ScreenshotCaptured>, mut st: ResMut<State>| st.saved = true);
            } else if st.saved {
                st.requested = false;
                st.jobs.pop_front();
            }
        }
        Job::Exit => {
            st.after_save += 1;
            if st.after_save > FRAMES_AFTER_SAVE {
                if let Some(r) = runtime_q.iter().next() {
                    println!("CLOTH substeps={} failure={:?}", r.substeps(), r.failure());
                }
                exit.write(AppExit::Success);
            }
        }
    }
}
