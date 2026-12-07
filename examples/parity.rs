//! The game against golem's preview (`Ladvien/golem_mcp` #279): plays a dressed GLB's clip headless with the cloth
//! plugin, as a game plays it, and compares every garment bone, frame by frame, with the keys golem baked into the
//! preview of the same file (`<name>.preview.glb`, beside it), within bounds set by how far the preview itself moves
//! under float32-sized noise (its conditioning ensemble).
//!
//! The preview is golem's reference: the same kernel in `f64`, driven as a game drives its cloth (golem's
//! `preview_worker`): the clip sampled at every 60 Hz solver frame, the cloth starting still in the file's settled
//! state at the bind pose, the skeleton carried to the clip's first pose joint by joint. The game is this crate's
//! plugin in `f32`, at a fixed 1/60 s frame, with Bevy's `AnimationPlayer` posing the skeleton from the game file's own
//! clip at each solver frame's time. The run replays the preview's `schedule` (`extras.golem_preview.schedule`): the
//! cloth starts still at rest (where the plugin places it: the file's settled state), the skeleton is carried to the
//! clip's first pose over `ramp_frames` frames (each joint's local transform blended from its rest, a rotation by
//! slerp), then `lead_in_cycles` unkeyed cycles of the clip's first `lead_in_frames` frames, then the keyed frames.
//! Every file is spawned in one app and posed at the same times; each garment bone's `GlobalTransform` in the game
//! (driven by the cloth) is compared with the same bone's in the preview (played from its keys). A bone's world
//! position is its driving particle's, so the position difference is the cloth's.
//!
//! **The bounds** (#279, decision 2). Per garment and clip, the 95th percentile of the game's distance from the preview
//! over every bone and keyed frame is held to `P95_POSITION_MM_MAX` and `P95_ROTATION_RAD_MAX`. Every bone at every
//! keyed frame is held to max(floor, spread): the floor is `FLOOR_POSITION_MM` and `FLOOR_ROTATION_RAD`; the spread is
//! the largest distance of the preview from any member of its conditioning ensemble, `PERTURB_SEEDS` bakes of the same
//! file whose drive golem moved by `PERTURB_ULPS` float32 ulps per joint-matrix entry, each from its own seed
//! (`<name>.preview.ulps<K>.seed<S>.glb`, beside the preview). Where the clip is ill-conditioned (a fast turn swings a
//! cape whose path a float32 rounding changes), the spread is the bound; a bone and frame whose spread is over the floor
//! has used the envelope. A garment whose share of such bone-frames in the clip is over `ENVELOPE_SHARE_MAX` is refused
//! as `reference_ill_conditioned` and not asserted: the preview is no reference for it. The clip's other garments are.
//!
//! A comparison means something only when every file was solved by one kernel: the preview names the bevy_drape commit
//! golem's extension was built from (`extras.golem_preview.kernel.bevy_drape`), the run refuses the preview unless that
//! commit's `src/` is this checkout's, committed, and refuses a member that names another commit, schedule or clip.
//!
//! ```text
//! cargo run --release --example parity -- glb=walk_turn.glb out=parity.json
//! cargo run --release --example parity -- ensemble     # prints the ensemble golem must bake: K and the seeds
//! ```
//!
//! Arguments (`key=value`): `glb` (the game file; its preview and ensemble beside it), `out` (the JSON written), `keys`
//! (compare only the first this many keyed frames; default all), `bones` (optional: a JSON of every garment bone's
//! local transform in the game at each keyed frame, by name, to key into a copy of the preview and look at the game's
//! cloth in Blender). Exit 0: every asserted garment within the bounds (the refused ones listed: `asserted N, refused
//! M: <garment>@<clip>`). Exit 1: an asserted garment out of them (the JSON says where). Exit 2: refused, with
//! `refused: <rule>: <detail>` (`reference_ill_conditioned`, after the JSON is written, when no garment is left).
//!
//! The JSON holds the kernel check, the schedule, the key times, the bounds, the verdict, the asserted and refused
//! garments, and per garment (each cloth of the file): its status and envelope share, its bones, the position
//! difference (file units and millimetres of the dressing: the file states its unit through its gravity, which golem
//! writes as 9.81 m/s^2 in the file's units) and the rotation difference (radians), each as the maximum and the 95th
//! percentile over every bone and keyed frame, the worst frame and bone, and the maximum and 95th percentile of every
//! frame; the spread the same way; the bone-frames over their bound and over the floor; the worst bone-frame against
//! its bound, with each member's distance there; the frames where the game is farthest from the preview, with each
//! member's distance there; and the step's cost per frame (the plugin's `Step` and `Drive` sets, milliseconds).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy::animation::graph::{AnimationGraph, AnimationGraphHandle, AnimationNodeIndex};
use bevy::animation::{AnimationClip, AnimationPlayer, AnimationPlugin, AnimationTargetId};
use bevy::app::AnimationSystems;
use bevy::asset::{AssetPlugin, AssetServer};
use bevy::ecs::name::Name;
use bevy::gltf::{GltfAssetLabel, GltfPlugin};
use bevy::image::{CompressedImageFormatSupport, CompressedImageFormats, ImagePlugin};
use bevy::math::DVec3;
use bevy::mesh::MeshPlugin;
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::prelude::*;
use bevy::transform::TransformPlugin;
use bevy::world_serialization::{WorldAssetRoot, WorldSerializationPlugin};
use bevy_drape::{
    ClothFaults, ClothPlugin, ClothRejected, ClothRuntime, ClothSettings, ClothSystems, ClothTimestep,
    GolemAttributes,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

/// The cloth frame rate, Hz: the preview's solver frame (`key_rate_hz`).
const FRAME_HZ: f64 = 60.0;
/// One cloth frame, seconds.
const FRAME_S: f32 = (1.0 / FRAME_HZ) as f32;
/// The frames to wait for the files to load before giving up.
const LOAD_FRAMES_MAX: u32 = 3000;
/// The gravity golem writes, in m/s^2, in the file's units (`golem_blender.dressing.xpbd.rig.GRAVITY_MPS2`): the
/// file's unit is this over the length of its gravity, in metres.
const GRAVITY_MPS2: f64 = 9.81;
/// At rest the game's skeleton must stand in its bind pose, where the preview's ramp starts (each skinning matrix the
/// identity): every body joint's skinning matrix within this of its garment's world matrix, entry by entry. Chosen:
/// some fifty `f32` steps of a 1-unit coordinate through a chain of a dozen parents, far below a millimetre.
const BIND_TOL: f32 = 1e-4;
/// The preview's bones are prefixed by this (golem's `gb_` naming); nothing else in a golem file is.
const BONE_PREFIX: &str = "gb_";
/// Millimetres in a metre.
const MM_PER_M: f64 = 1000.0;
/// Milliseconds in a second.
const MS_PER_S: f64 = 1000.0;
/// The percentile reported beside the maximum, and the one the P95 bounds hold.
const PERCENTILE: f64 = 95.0;

/// The 95th percentile of the game's distance from the preview over every bone and keyed frame of a garment, mm
/// (#279, decision 2: chosen, a tenth of a millimetre-scale fold and some 25x the float32 level measured on the walk,
/// 0.004-0.019 mm).
const P95_POSITION_MM_MAX: f64 = 0.5;
/// The same for the bones' rotations, radians (decision 2: chosen, some 30x the walk's measured 3.3e-5-9.6e-5).
const P95_ROTATION_RAD_MAX: f64 = 5e-3;
/// Every bone at every keyed frame is within this of the preview, mm, or within the ensemble's spread where that is
/// larger (decision 2: chosen, 50x the largest single bone-frame the walk showed, 0.037 mm; under any fold a viewer
/// could see).
const FLOOR_POSITION_MM: f64 = 1.0;
/// The same for rotations, radians (decision 2: chosen, 40x the walk's largest, 2.4e-4).
const FLOOR_ROTATION_RAD: f64 = 1e-2;
/// K: the float32 ulps golem moves each entry of the conditioning ensemble's joint matrices by. Measured, not chosen
/// (#279, decision 3): the smallest integer K whose ensemble P95 spread at the bones reaches the game's measured P95
/// distance from the preview on the well-conditioned walk, for every garment of both bodies, swept over K = 8..32
/// (bevy_drape 0f95fd0, bmb, the regular_female and regular_male skirt fixtures, `PERTURB_SEEDS` seeds). The spread
/// grows linearly with K: per ulp, 0.00040 mm (female skirt), 0.00042 (male skirt), 0.00068 (female cape), 0.00074
/// (male cape). The game's P95: 0.0044, 0.0040, 0.0122, 0.0191 mm, reached at K = 12, 10, 18 and 26. The male cape
/// sets it.
const PERTURB_ULPS: u64 = 26;
/// The members of the conditioning ensemble: seeds 1..=this (decision 2: four, as asked; the K sweep's spread at four
/// seeds grew smoothly and linearly in K, so more seeds would move the P95 spread little).
const PERTURB_SEEDS: u64 = 4;
/// The largest share of a garment-clip's bone-frames whose ensemble spread may be over the floor (in position or
/// rotation) before the preview is no reference for that garment in that clip, and the run refuses it by name as
/// `reference_ill_conditioned` instead of asserting it (#279, decision 5). The other garments of the clip are still
/// asserted; a clip with nothing left asserted is refused whole.
///
/// Set between the measured shares (bevy_drape 0f95fd0, K = 26, four seeds; the skirt fixtures and nora's and theo's
/// travellers, walk and walk_turn): 0.083 for regular_female's cape in walk_turn and 0.000 for every other
/// garment-clip. That cape's corner bone p41 snaps through a 400 degree/s turn: in the game at frame 288 (10.7 mm from
/// the preview), in the ensemble at frames 290-294 (14-32 mm from it, by seed), the same snap a few frames apart. A
/// per-bone-frame envelope cannot follow a snap whose timing the reference does not pin down, and an envelope widened
/// in time would weaken the check everywhere, so the garment-clip is refused rather than asserted.
///
/// The share is read from the reference ensemble alone (the preview against its members), never from the game, so a
/// bug in the game's kernel cannot make a garment-clip refusable: the refusal cannot hide a kernel bug. The refused
/// garment-clips are listed in the run's summary and JSON, so a new one after a kernel change is seen.
const ENVELOPE_SHARE_MAX: f64 = 0.01;
/// The frames reported where the game is farthest from the preview, each with the members' distances there.
const EVENT_FRAMES: usize = 5;

/// A refusal: `rule: detail`.
type Refused = String;

fn refuse(rule: &str, detail: impl std::fmt::Display) -> Refused {
    format!("{rule}: {detail}")
}

/// The rule a garment-clip the ensemble spreads over too much of is refused by (and a clip with no garment left).
const RULE_ILL_CONDITIONED: &str = "reference_ill_conditioned";

/// How the preview's solve reached its keyed frames (golem's `preview_worker.schedule`).
#[derive(Debug)]
struct Schedule {
    ramp_frames: usize,
    lead_in_frames: usize,
    lead_in_cycles: usize,
    raw: Value,
}

/// What the run reads from the preview or a member of its ensemble.
struct Reference {
    kernel: String,
    schedule: Schedule,
    clip: String,
    /// The keys' times, seconds: the preview's solver frames.
    times: Vec<f32>,
    /// `(ulps, seed)` for a member of the ensemble, `None` for the preview.
    perturbation: Option<(u64, u64)>,
}

/// A GLB's JSON chunk, and the file parsed by the `gltf` crate for its accessors.
fn glb(path: &Path) -> Result<(Value, bevy::gltf::gltf::Gltf), Refused> {
    let bytes =
        std::fs::read(path).map_err(|e| refuse("file_unreadable", format!("{}: {e}", path.display())))?;
    let parsed = bevy::gltf::gltf::Gltf::from_slice(&bytes)
        .map_err(|e| refuse("not_a_glb", format!("{}: {e}", path.display())))?;
    let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json = serde_json::from_slice(&bytes[20..20 + length])
        .map_err(|e| refuse("not_a_glb", format!("{}: {e}", path.display())))?;
    Ok((json, parsed))
}

fn count(value: &Value, key: &str) -> Result<usize, Refused> {
    value[key]
        .as_u64()
        .map(|n| n as usize)
        .ok_or_else(|| refuse("preview_schedule_malformed", format!("{key} is {}", value[key])))
}

fn read_reference(path: &Path, game_file: &str) -> Result<Reference, Refused> {
    let (json, gltf) = glb(path)?;
    let extras = &json["extras"]["golem_preview"];
    if !extras.is_object() {
        return Err(refuse("not_a_preview", format!("{} has no extras.golem_preview", path.display())));
    }
    if extras["game_file"] != game_file {
        return Err(refuse(
            "preview_of_another_file",
            format!("{} is the preview of {}, not {game_file}", path.display(), extras["game_file"]),
        ));
    }
    let kernel = extras["kernel"]["bevy_drape"].as_str().ok_or_else(|| {
        refuse(
            "preview_names_no_kernel",
            format!(
                "{} does not say which bevy_drape solved it; bake it again with a golem that does",
                path.display()
            ),
        )
    })?;
    let perturbation = match &extras["perturbation"] {
        Value::Null if extras.get("perturbation").is_some() => None,
        Value::Object(p) => {
            match (p.get("ulps").and_then(Value::as_u64), p.get("seed").and_then(Value::as_u64)) {
                (Some(ulps), Some(seed)) => Some((ulps, seed)),
                _ => {
                    return Err(refuse(
                        "perturbation_malformed",
                        format!("{}: {}", path.display(), extras["perturbation"]),
                    ));
                }
            }
        }
        other => {
            return Err(refuse(
                "preview_states_no_perturbation",
                format!(
                    "{} states perturbation {other}; bake it again with a golem that states it",
                    path.display()
                ),
            ));
        }
    };
    let raw = extras["schedule"].clone();
    if !raw.is_object() {
        return Err(refuse("preview_names_no_schedule", format!("{} has no schedule", path.display())));
    }
    // The run starts the cloth where the plugin does (the file's settled state, at rest) and ramps the skeleton joint
    // by joint; a preview that started or ramped otherwise is another drive.
    for (key, want) in [("start", "file_settled"), ("ramp", "joint_slerp")] {
        if raw[key] != want {
            return Err(refuse(
                "preview_drive_differs",
                format!("{}'s schedule has {key} {}, not {want}", path.display(), raw[key]),
            ));
        }
    }
    let schedule = Schedule {
        ramp_frames: count(&raw, "ramp_frames")?,
        lead_in_frames: count(&raw, "lead_in_frames")?,
        lead_in_cycles: count(&raw, "lead_in_cycles")?,
        raw,
    };
    let rate = extras["key_rate_hz"].as_f64().unwrap_or(f64::NAN);
    if rate != FRAME_HZ {
        return Err(refuse(
            "key_rate_not_the_frame",
            format!("the preview keys {rate} Hz; this run steps {FRAME_HZ} Hz"),
        ));
    }
    let mut animations = gltf.document.animations();
    let (Some(animation), None) = (animations.next(), animations.next()) else {
        return Err(refuse("preview_needs_one_clip", path.display()));
    };
    let mut times: Option<Vec<f32>> = None;
    for channel in animation.channels() {
        if !channel.target().node().name().is_some_and(|n| n.starts_with(BONE_PREFIX)) {
            continue;
        }
        let reader = channel.reader(|buffer| match buffer.source() {
            bevy::gltf::gltf::buffer::Source::Bin => gltf.blob.as_deref(),
            bevy::gltf::gltf::buffer::Source::Uri(_) => None,
        });
        let these: Vec<f32> =
            reader.read_inputs().ok_or_else(|| refuse("key_times_unreadable", path.display()))?.collect();
        match &times {
            None => times = Some(these),
            Some(first) if *first == these => {}
            Some(_) => return Err(refuse("keys_on_different_times", path.display())),
        }
    }
    let times = times.ok_or_else(|| refuse("preview_keys_no_bone", path.display()))?;
    if schedule.lead_in_frames + 1 > times.len() {
        return Err(refuse(
            "lead_in_longer_than_clip",
            format!("{} lead-in frames for {} keys", schedule.lead_in_frames, times.len()),
        ));
    }
    Ok(Reference {
        kernel: kernel.to_owned(),
        schedule,
        clip: extras["clip"].as_str().unwrap_or("").to_owned(),
        times,
        perturbation,
    })
}

/// The conditioning ensemble's file names beside the game file `<stem>.glb`, by seed.
fn ensemble_files(stem: &str) -> Vec<(u64, String)> {
    (1..=PERTURB_SEEDS)
        .map(|seed| (seed, format!("{stem}.preview.ulps{PERTURB_ULPS}.seed{seed}.glb")))
        .collect()
}

/// Reads every member of the preview's ensemble and checks it is the preview's own, moved: the same kernel, clip,
/// schedule and key times, and the perturbation its name says.
fn read_ensemble(
    dir: &Path,
    stem: &str,
    game_file: &str,
    preview: &Reference,
) -> Result<Vec<String>, Refused> {
    let mut files = Vec::new();
    for (seed, file) in ensemble_files(stem) {
        let path = dir.join(&file);
        if !path.is_file() {
            return Err(refuse(
                "ensemble_member_missing",
                format!(
                    "{file}: bake it beside the preview with golem: python -m golem_mcp.preview_worker --glb {game_file} \
                     --report <json> --perturb-ulps {PERTURB_ULPS} --perturb-seed {seed}"
                ),
            ));
        }
        let member = read_reference(&path, game_file)?;
        let differs = |what: &str| {
            refuse("ensemble_member_differs", format!("{file}: its {what} is not the preview's"))
        };
        if member.perturbation != Some((PERTURB_ULPS, seed)) {
            return Err(refuse(
                "ensemble_member_differs",
                format!("{file} states perturbation {:?}, not ({PERTURB_ULPS}, {seed})", member.perturbation),
            ));
        }
        if member.kernel != preview.kernel {
            return Err(differs("kernel"));
        }
        if member.schedule.raw != preview.schedule.raw {
            return Err(differs("schedule"));
        }
        if member.clip != preview.clip || member.times != preview.times {
            return Err(differs("clip"));
        }
        files.push(file);
    }
    Ok(files)
}

fn git(args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .output()
        .map_err(|e| format!("git {args:?}: {e}"))?;
    if !out.status.success() {
        return Err(format!("git {args:?}: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// The two kernels: the commit golem's extension was built from and this checkout's, and their `src/` trees, which
/// must be one tree (the kernel is `src/`; a commit that changes only examples, tests or docs solves the same).
fn kernel_check(preview: &str) -> Result<Value, Refused> {
    let unavailable = |e| refuse("kernel_unknown", e);
    let head = git(&["rev-parse", "HEAD"]).map_err(unavailable)?;
    let dirty = git(&["status", "--porcelain", "--", "src"]).map_err(unavailable)?;
    if !dirty.is_empty() {
        return Err(refuse(
            "kernel_tree_dirty",
            format!(
                "this checkout's src/ has uncommitted changes, so no commit names the kernel it builds: {dirty}"
            ),
        ));
    }
    let ours = git(&["rev-parse", "HEAD:src"]).map_err(unavailable)?;
    let theirs = git(&["rev-parse", &format!("{preview}:src")]).map_err(|e| {
        refuse(
            "kernel_revision_unknown",
            format!("the preview was solved by bevy_drape {preview}, which this checkout does not hold (fetch it): {e}"),
        )
    })?;
    if ours != theirs {
        return Err(refuse(
            "kernel_revisions_differ",
            format!(
                "the preview was solved by bevy_drape {preview} (src tree {theirs}); this run builds {head} (src tree {ours})"
            ),
        ));
    }
    Ok(json!({ "preview": preview, "game": head, "src_tree": ours }))
}

/// The cost of each stepping frame, milliseconds: the plugin's `Step` set and its `Drive` set.
#[derive(Resource, Default)]
struct Clock {
    on: bool,
    started: Option<Instant>,
    stepped: Option<Instant>,
    step_ms: Vec<f64>,
    drive_ms: Vec<f64>,
}

fn clock_start(mut clock: ResMut<Clock>) {
    clock.started = Some(Instant::now());
}

fn clock_stepped(mut clock: ResMut<Clock>) {
    clock.stepped = Some(Instant::now());
}

fn clock_driven(mut clock: ResMut<Clock>) {
    let now = Instant::now();
    if let (true, Some(started), Some(stepped)) = (clock.on, clock.started, clock.stepped) {
        clock.step_ms.push((stepped - started).as_secs_f64() * MS_PER_S);
        clock.drive_ms.push((now - stepped).as_secs_f64() * MS_PER_S);
    }
}

fn descendants(world: &World, root: Entity) -> Vec<Entity> {
    let mut out = vec![root];
    let mut at = 0;
    while at < out.len() {
        if let Some(children) = world.get::<Children>(out[at]) {
            out.extend(children.iter());
        }
        at += 1;
    }
    out
}

fn named(world: &World, root: Entity) -> HashMap<String, Entity> {
    descendants(world, root)
        .into_iter()
        .filter_map(|e| world.get::<Name>(e).map(|n| (n.as_str().to_owned(), e)))
        .collect()
}

/// The first entity at or under `root` with a `C`.
fn under<C: Component>(world: &World, root: Entity) -> Option<Entity> {
    descendants(world, root).into_iter().find(|&e| world.get::<C>(e).is_some())
}

/// One file of the comparison: a scene, its player and its clip's graph node.
struct Side {
    file: String,
    root: Entity,
    player: Entity,
    node: AnimationNodeIndex,
}

fn seek(app: &mut App, side: &Side, time_s: f32) {
    let mut player = app.world_mut().get_mut::<AnimationPlayer>(side.player).unwrap();
    if player.animation(side.node).is_none() {
        player.play(side.node).pause();
    }
    player.animation_mut(side.node).unwrap().set_seek_time(time_s);
}

/// The angle between two rotations, radians, in `f64` (`2 atan2(|v|, |w|)` of the relative quaternion: exact near 0,
/// where `acos` of a dot product loses half its digits).
fn angle(a: Quat, b: Quat) -> f64 {
    let r = a.as_dquat().inverse() * b.as_dquat();
    let r = if r.w < 0.0 { -r } else { r };
    2.0 * DVec3::new(r.x, r.y, r.z).length().atan2(r.w)
}

fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    let rank = ((p / 100.0) * (values.len() - 1) as f64).round() as usize;
    values[rank]
}

/// Per keyed frame, per bone: a distance.
type Frames = Vec<Vec<f64>>;

/// The maximum and 95th percentile of `frames` (scaled by `scale`) over every bone and frame, the worst frame and bone,
/// and every frame's maximum and 95th percentile.
fn summary(frames: &Frames, scale: f64, names: &[String]) -> Value {
    let (mut worst, mut worst_frame, mut worst_bone) = (f64::NEG_INFINITY, 0, 0);
    let mut all = Vec::new();
    let mut per_frame_max = Vec::new();
    let mut per_frame_p95 = Vec::new();
    for (k, frame) in frames.iter().enumerate() {
        for (b, &d) in frame.iter().enumerate() {
            if d > worst {
                (worst, worst_frame, worst_bone) = (d, k, b);
            }
        }
        all.extend(frame.iter().map(|d| d * scale));
        per_frame_max.push(frame.iter().copied().fold(0.0, f64::max) * scale);
        per_frame_p95.push(percentile(&mut frame.iter().map(|d| d * scale).collect::<Vec<_>>(), PERCENTILE));
    }
    json!({
        "max": worst * scale,
        "p95": percentile(&mut all, PERCENTILE),
        "worst_frame": worst_frame,
        "worst_bone": names.get(worst_bone),
        "per_frame_max": per_frame_max,
        "per_frame_p95": per_frame_p95,
    })
}

/// One measure (position in mm, or rotation in radians) of a garment over every keyed frame: the game's distance from
/// the preview, and each member's of the ensemble, per frame, bone and member.
struct Measure<'a> {
    game: &'a Frames,
    members: &'a [Frames],
    scale: f64,
    floor: f64,
    p95_max: f64,
}

impl Measure<'_> {
    /// The spread at bone `b` of frame `k`: the largest distance of the preview from a member, scaled.
    fn spread(&self, k: usize, b: usize) -> f64 {
        self.members.iter().map(|m| m[k][b]).fold(0.0, f64::max) * self.scale
    }

    fn bound(&self, k: usize, b: usize) -> f64 {
        self.floor.max(self.spread(k, b))
    }

    fn spreads(&self) -> Frames {
        (0..self.game.len())
            .map(|k| (0..self.game[k].len()).map(|b| self.spread(k, b) / self.scale).collect())
            .collect()
    }

    /// Each member's distance from the preview at bone `b` of frame `k`, scaled.
    fn at(&self, k: usize, b: usize) -> Vec<f64> {
        self.members.iter().map(|member| member[k][b] * self.scale).collect()
    }
}

/// A bone-frame against its bound: frame, bone, which measure (0 position, 1 rotation), the game's distance, the
/// bound, each member's distance.
type NearestBound = (usize, usize, usize, f64, f64, Vec<f64>);

/// A garment's verdict over every keyed frame and bone.
#[derive(Debug, PartialEq)]
struct Judged {
    /// Bone-frames.
    bone_frames: usize,
    /// Bone-frames whose spread is over the floor (in position or rotation): their bound is the ensemble's.
    envelope: usize,
    /// Bone-frames farther from the preview than their bound (in position or rotation).
    over_bound: usize,
    /// The 95th percentile of the game's distance, position (mm) and rotation (rad), and whether each is within its
    /// bound.
    p95: [(f64, bool); 2],
    /// The bone-frame farthest from its bound (the largest distance over bound, in position or rotation).
    worst: Option<NearestBound>,
    /// The `EVENT_FRAMES` frames where the game is farthest from the preview in position, farthest first: frame, the
    /// bone farthest there, the game's distance (mm), each member's distance at that bone (mm).
    events: Vec<(usize, usize, f64, Vec<f64>)>,
}

/// A garment-clip's verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Pass,
    Fail,
    /// `reference_ill_conditioned`: not asserted.
    Refused,
}

impl Status {
    fn name(self) -> &'static str {
        match self {
            Status::Pass => "pass",
            Status::Fail => "fail",
            Status::Refused => "refused",
        }
    }
}

impl Judged {
    /// The share of the garment's bone-frames whose bound is the ensemble's: read from the reference ensemble alone.
    fn envelope_share(&self) -> f64 {
        self.envelope as f64 / self.bone_frames.max(1) as f64
    }

    fn status(&self) -> Status {
        if self.envelope_share() > ENVELOPE_SHARE_MAX {
            Status::Refused
        } else if self.over_bound == 0 && self.p95.iter().all(|&(_, ok)| ok) {
            Status::Pass
        } else {
            Status::Fail
        }
    }
}

/// Judges one garment by its two measures (#279, decision 2).
fn judge(measures: &[Measure; 2]) -> Judged {
    let frames = measures[0].game.len();
    let bones = measures[0].game.first().map_or(0, Vec::len);
    let (mut envelope, mut over_bound) = (0, 0);
    let mut worst: Option<(f64, NearestBound)> = None;
    for k in 0..frames {
        for b in 0..bones {
            let mut enveloped = false;
            let mut over = false;
            for (which, m) in measures.iter().enumerate() {
                let (distance, bound) = (m.game[k][b] * m.scale, m.bound(k, b));
                enveloped |= m.spread(k, b) > m.floor;
                over |= distance > bound;
                let ratio = distance / bound;
                if worst.as_ref().is_none_or(|(r, _)| ratio > *r) {
                    worst = Some((ratio, (k, b, which, distance, bound, m.at(k, b))));
                }
            }
            envelope += usize::from(enveloped);
            over_bound += usize::from(over);
        }
    }
    let p95 = measures.each_ref().map(|m| {
        let mut all: Vec<f64> = m.game.iter().flatten().map(|d| d * m.scale).collect();
        let p = percentile(&mut all, PERCENTILE);
        (p, p <= m.p95_max)
    });
    let position = &measures[0];
    let mut events: Vec<(usize, usize, f64)> = (0..frames)
        .filter_map(|k| {
            (0..bones)
                .map(|b| (k, b, position.game[k][b] * position.scale))
                .max_by(|x, y| x.2.total_cmp(&y.2))
        })
        .collect();
    events.sort_by(|x, y| y.2.total_cmp(&x.2));
    let events =
        events.into_iter().take(EVENT_FRAMES).map(|(k, b, d)| (k, b, d, position.at(k, b))).collect();
    Judged { bone_frames: frames * bones, envelope, over_bound, p95, worst: worst.map(|(_, w)| w), events }
}

/// The clip's verdict from its garments': refused when no garment is asserted (each is `reference_ill_conditioned`),
/// fail when an asserted one fails, else pass.
fn verdict(judged: &[Judged]) -> Status {
    let asserted: Vec<Status> = judged.iter().map(Judged::status).filter(|&s| s != Status::Refused).collect();
    if asserted.is_empty() {
        Status::Refused
    } else if asserted.contains(&Status::Fail) {
        Status::Fail
    } else {
        Status::Pass
    }
}

/// One garment, every keyed frame: the position (file units) and rotation (radians) distances per bone, the game's
/// from the preview and each member's from the preview, and each game bone's local transform (translation, rotation
/// `xyzw`), the keys the game would have baked.
struct Garment {
    name: String,
    /// The game's bone, the same bone in each reference (the preview, then the members), its name.
    bones: Vec<(Entity, Vec<Entity>, String)>,
    position: Frames,
    rotation: Frames,
    member_position: Vec<Frames>,
    member_rotation: Vec<Frames>,
    local: Vec<Vec<([f32; 3], [f32; 4])>>,
}

impl Garment {
    fn new(name: String, members: usize) -> Self {
        Self {
            name,
            bones: Vec::new(),
            position: Vec::new(),
            rotation: Vec::new(),
            member_position: vec![Vec::new(); members],
            member_rotation: vec![Vec::new(); members],
            local: Vec::new(),
        }
    }

    fn record(&mut self, world: &World) {
        let at = |e: Entity| world.get::<GlobalTransform>(e).unwrap().to_scale_rotation_translation();
        let (mut position, mut rotation, mut local) = (Vec::new(), Vec::new(), Vec::new());
        let members = self.member_position.len();
        let (mut member_position, mut member_rotation) =
            (vec![Vec::new(); members], vec![Vec::new(); members]);
        for (game, references, _) in &self.bones {
            let (_, g_turn, g_at) = at(*game);
            let (_, p_turn, p_at) = at(references[0]);
            position.push(g_at.as_dvec3().distance(p_at.as_dvec3()));
            rotation.push(angle(g_turn, p_turn));
            for (m, &member) in references[1..].iter().enumerate() {
                let (_, m_turn, m_at) = at(member);
                member_position[m].push(m_at.as_dvec3().distance(p_at.as_dvec3()));
                member_rotation[m].push(angle(m_turn, p_turn));
            }
            let own = world.get::<Transform>(*game).unwrap();
            local.push((own.translation.to_array(), own.rotation.to_array()));
        }
        self.position.push(position);
        self.rotation.push(rotation);
        for (m, (p, r)) in member_position.into_iter().zip(member_rotation).enumerate() {
            self.member_position[m].push(p);
            self.member_rotation[m].push(r);
        }
        self.local.push(local);
    }

    fn names(&self) -> Vec<String> {
        self.bones.iter().map(|(_, _, name)| name.clone()).collect()
    }

    fn measures(&self, mm: f64) -> [Measure<'_>; 2] {
        [
            Measure {
                game: &self.position,
                members: &self.member_position,
                scale: mm,
                floor: FLOOR_POSITION_MM,
                p95_max: P95_POSITION_MM_MAX,
            },
            Measure {
                game: &self.rotation,
                members: &self.member_rotation,
                scale: 1.0,
                floor: FLOOR_ROTATION_RAD,
                p95_max: P95_ROTATION_RAD_MAX,
            },
        ]
    }

    /// Each bone's local transforms over the keyed frames, by name.
    fn keys(&self) -> Value {
        let bones = self.bones.iter().enumerate().map(|(b, (_, _, name))| {
            let (translation, rotation): (Vec<_>, Vec<_>) = self.local.iter().map(|frame| frame[b]).unzip();
            (name.clone(), json!({ "translation": translation, "rotation": rotation }))
        });
        Value::Object(bones.collect())
    }

    fn report(&self, mm: f64, judged: &Judged) -> Value {
        let names = self.names();
        let [position, rotation] = self.measures(mm);
        let worst = judged.worst.as_ref().map(|(k, b, which, distance, bound, members)| {
            let measure = ["position_mm", "rotation_rad"][*which];
            json!({
                "frame": k,
                "bone": names[*b],
                "measure": measure,
                "game": distance,
                "bound": bound,
                "members": members,
            })
        });
        let events: Vec<Value> = judged
            .events
            .iter()
            .map(|(k, b, distance, members)| {
                json!({ "frame": k, "bone": names[*b], "game_mm": distance, "members_mm": members })
            })
            .collect();
        json!({
            "name": self.name,
            "status": judged.status().name(),
            "envelope_share": judged.envelope_share(),
            "bones": self.bones.len(),
            "position_units": summary(&self.position, 1.0, &names),
            "position_mm": summary(&self.position, mm, &names),
            "rotation_rad": summary(&self.rotation, 1.0, &names),
            "spread_position_mm": summary(&position.spreads(), mm, &names),
            "spread_rotation_rad": summary(&rotation.spreads(), 1.0, &names),
            "bone_frames": judged.bone_frames,
            "envelope_bone_frames": judged.envelope,
            "over_bound_bone_frames": judged.over_bound,
            "p95_position_mm": { "value": judged.p95[0].0, "max": P95_POSITION_MM_MAX, "ok": judged.p95[0].1 },
            "p95_rotation_rad": { "value": judged.p95[1].0, "max": P95_ROTATION_RAD_MAX, "ok": judged.p95[1].1 },
            "nearest_its_bound": worst,
            "farthest_frames": events,
        })
    }
}

fn summary_ms(values: &[f64]) -> Value {
    let mut v = values.to_vec();
    json!({
        "frames": v.len(),
        "median": percentile(&mut v, 50.0),
        "p95": percentile(&mut v, PERCENTILE),
        "max": v.last().copied().unwrap_or(f64::NAN),
    })
}

fn update(app: &mut App) -> Result<(), Refused> {
    app.update();
    if let Some(f) = app.world().resource::<ClothFaults>().all().first() {
        return Err(refuse(
            "cloth_refused",
            format!("{}: cloth {:?}: {}: {}", f.path, f.cloth, f.rule, f.detail),
        ));
    }
    let runtimes: Vec<String> = app
        .world_mut()
        .query::<&ClothRuntime>()
        .iter(app.world())
        .filter_map(|r| r.failure().map(str::to_owned))
        .collect();
    if let Some(failure) = runtimes.first() {
        return Err(refuse("cloth_failed", failure));
    }
    Ok(())
}

/// The game's skeleton at rest is its bind pose: every body joint of every garment's skin carries the garment's
/// world matrix (its skinning matrix is the identity, where the preview's ramp starts).
fn check_bind(world: &World, root: Entity) -> Result<(), Refused> {
    let binds = world.resource::<Assets<SkinnedMeshInverseBindposes>>();
    let mut worst = (0.0_f32, String::new());
    for entity in descendants(world, root) {
        let Some(skin) = world.get::<SkinnedMesh>(entity) else { continue };
        let garment = world.get::<GlobalTransform>(entity).unwrap().to_matrix();
        let ibm = binds.get(&skin.inverse_bindposes).unwrap();
        for (joint, m) in skin.joints.iter().zip(ibm.iter()) {
            let name = world.get::<Name>(*joint).map_or(String::new(), |n| n.as_str().to_owned());
            if name.starts_with(BONE_PREFIX) {
                continue;
            }
            let skinning = world.get::<GlobalTransform>(*joint).unwrap().to_matrix() * *m;
            let off = (skinning - garment).to_cols_array().iter().fold(0.0_f32, |a, v| a.max(v.abs()));
            if off > worst.0 {
                worst = (off, name);
            }
        }
    }
    if worst.0 > BIND_TOL {
        return Err(refuse(
            "rest_is_not_bind",
            format!("joint {} is {} off its bind at rest (over {BIND_TOL})", worst.1, worst.0),
        ));
    }
    Ok(())
}

fn run(args: &HashMap<String, String>) -> Result<Value, Refused> {
    let get = |k: &str| args.get(k).cloned().ok_or_else(|| refuse("argument_missing", format!("{k}=...")));
    let glb_path = PathBuf::from(get("glb")?).canonicalize().map_err(|e| refuse("file_unreadable", e))?;
    let out = get("out")?;
    let dir = glb_path.parent().unwrap().to_path_buf();
    let game_file = glb_path.file_name().unwrap().to_string_lossy().into_owned();
    let stem = game_file.strip_suffix(".glb").ok_or_else(|| refuse("not_a_glb", &game_file))?;
    let preview_file = format!("{stem}.preview.glb");
    let preview = read_reference(&dir.join(&preview_file), &game_file)?;
    if let Some(perturbation) = preview.perturbation {
        return Err(refuse(
            "not_the_preview",
            format!("{preview_file} is a member of an ensemble, {perturbation:?}"),
        ));
    }
    let members = read_ensemble(&dir, stem, &game_file, &preview)?;
    let kernel = kernel_check(&preview.kernel)?;
    let (game_json, _) = glb(&glb_path)?;
    let gravity: Vec<f64> = game_json["extensions"]["DARKINC_xpbd_cloth"]["solver"]["gravity"]
        .as_array()
        .map(|g| g.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default();
    if gravity.len() != 3 {
        return Err(refuse("game_file_has_no_cloth", &game_file));
    }
    let metres_per_unit = GRAVITY_MPS2 / DVec3::from_slice(&gravity).length();
    let keys = args
        .get("keys")
        .map_or(preview.times.len(), |k| k.parse::<usize>().unwrap().min(preview.times.len()));
    let times = &preview.times[..keys];

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin { file_path: dir.to_string_lossy().into_owned(), ..Default::default() },
        MeshPlugin,
        ImagePlugin::default(),
        GltfPlugin::default().with_golem_attributes(),
        WorldSerializationPlugin,
        AnimationPlugin,
        ClothPlugin { timestep: ClothTimestep::Fixed(FRAME_S) },
    ))
    .insert_resource(CompressedImageFormatSupport(CompressedImageFormats::NONE))
    .init_resource::<Clock>()
    .add_systems(
        PostUpdate,
        (
            clock_start.after(ClothSystems::Build).before(ClothSystems::Step),
            clock_stepped.after(ClothSystems::Step).before(ClothSystems::Drive),
            clock_driven.after(ClothSystems::Drive).before(TransformSystems::Propagate),
        )
            .after(AnimationSystems),
    );
    app.finish();
    app.cleanup();
    // While the files load the cloth takes no step: the preview's starts still, at rest.
    app.world_mut().resource_mut::<ClothSettings>().timestep = ClothTimestep::Fixed(0.0);

    // The game file, the preview, then the ensemble's members.
    let files: Vec<String> = [game_file.clone(), preview_file.clone()].into_iter().chain(members).collect();
    let server = app.world().resource::<AssetServer>().clone();
    let clips: Vec<Handle<AnimationClip>> =
        files.iter().map(|f| server.load(GltfAssetLabel::Animation(0).from_asset(f.clone()))).collect();
    let roots: Vec<Entity> = files
        .iter()
        .map(|f| {
            let scene = server.load(GltfAssetLabel::Scene(0).from_asset(f.clone()));
            app.world_mut().spawn(WorldAssetRoot(scene)).id()
        })
        .collect();
    let mut loaded = false;
    for _ in 0..LOAD_FRAMES_MAX {
        update(&mut app)?;
        if let Some(ClothRejected(why)) =
            under::<ClothRejected>(app.world(), roots[0]).and_then(|e| app.world().get(e))
        {
            return Err(refuse("cloth_rejected", why));
        }
        let clips_in = clips.iter().all(|c| app.world().resource::<Assets<AnimationClip>>().contains(c));
        let built = under::<ClothRuntime>(app.world(), roots[0]).is_some();
        if clips_in && built && roots.iter().all(|&r| under::<AnimationPlayer>(app.world(), r).is_some()) {
            loaded = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    if !loaded {
        let clips_in: Vec<bool> =
            clips.iter().map(|c| app.world().resource::<Assets<AnimationClip>>().contains(c)).collect();
        let players: Vec<bool> =
            roots.iter().map(|&r| under::<AnimationPlayer>(app.world(), r).is_some()).collect();
        let built = under::<ClothRuntime>(app.world(), roots[0]).is_some();
        return Err(refuse(
            "never_loaded",
            format!(
                "{files:?} in {LOAD_FRAMES_MAX} frames: clips loaded {clips_in:?}, players {players:?}, cloth built {built}"
            ),
        ));
    }
    let sides: Vec<Side> = files
        .iter()
        .zip(roots.iter().zip(&clips))
        .map(|(file, (&root, clip))| {
            let (graph, node) = AnimationGraph::from_clip(clip.clone());
            let graph = app.world_mut().resource_mut::<Assets<AnimationGraph>>().add(graph);
            let player = under::<AnimationPlayer>(app.world(), root).unwrap();
            app.world_mut().entity_mut(player).insert(AnimationGraphHandle(graph));
            Side { file: file.clone(), root, player, node }
        })
        .collect();
    let (game, references) = sides.split_first().unwrap();
    // The references stand at the clip's first key until the keyed frames: the preview's body is the first pose the
    // ramp carries the game's skeleton to.
    for reference in references {
        seek(&mut app, reference, times[0]);
    }
    update(&mut app)?;
    update(&mut app)?;
    check_bind(app.world(), game.root)?;

    let game_names = named(app.world(), game.root);
    let reference_names: Vec<HashMap<String, Entity>> =
        references.iter().map(|r| named(app.world(), r.root)).collect();
    let mut ramp = Vec::new();
    for (name, &entity) in &game_names {
        if name.starts_with(BONE_PREFIX) || app.world().get::<AnimationTargetId>(entity).is_none() {
            continue;
        }
        let in_preview = reference_names[0].get(name).ok_or_else(|| refuse("joint_not_in_preview", name))?;
        let first = *app.world().get::<Transform>(*in_preview).unwrap();
        ramp.push((entity, *app.world().get::<Transform>(entity).unwrap(), first));
    }
    let mut garments: Vec<Garment> = {
        let runtime =
            app.world().get::<ClothRuntime>(under::<ClothRuntime>(app.world(), game.root).unwrap()).unwrap();
        let layers = runtime.stack().layers();
        let mut garments: Vec<Garment> =
            layers.iter().map(|l| Garment::new(l.cloth.name.clone(), references.len() - 1)).collect();
        for (cloth, _, entity) in runtime.bones() {
            let name = app.world().get::<Name>(entity).unwrap().as_str().to_owned();
            let mut found = Vec::new();
            for (reference, names) in references.iter().zip(&reference_names) {
                found.push(*names.get(&name).ok_or_else(|| {
                    refuse(
                        "bone_not_in_preview",
                        format!("{name} of cloth {} in {}", layers[cloth].cloth.name, reference.file),
                    )
                })?);
            }
            garments[cloth].bones.push((entity, found, name));
        }
        garments
    };

    app.world_mut().resource_mut::<ClothSettings>().timestep = ClothTimestep::Fixed(FRAME_S);
    app.world_mut().resource_mut::<Clock>().on = true;
    let schedule = &preview.schedule;
    for frame in 1..=schedule.ramp_frames {
        let s = frame as f32 / schedule.ramp_frames as f32;
        for (entity, rest, first) in &ramp {
            let mut transform = app.world_mut().get_mut::<Transform>(*entity).unwrap();
            transform.translation = rest.translation.lerp(first.translation, s);
            transform.rotation = rest.rotation.slerp(first.rotation, s);
            transform.scale = rest.scale.lerp(first.scale, s);
        }
        update(&mut app)?;
    }
    let cycle = schedule.lead_in_frames;
    for _ in 0..schedule.lead_in_cycles {
        for frame in 1..=cycle {
            seek(&mut app, game, preview.times[frame % cycle]);
            update(&mut app)?;
        }
    }
    for garment in &mut garments {
        garment.record(app.world());
    }
    for &time in &times[1..] {
        for side in &sides {
            seek(&mut app, side, time);
        }
        update(&mut app)?;
        for garment in &mut garments {
            garment.record(app.world());
        }
    }

    let mm = metres_per_unit * MM_PER_M;
    let judged: Vec<Judged> = garments.iter().map(|g| judge(&g.measures(mm))).collect();
    let status = verdict(&judged);
    let refused: Vec<String> = garments
        .iter()
        .zip(&judged)
        .filter(|(_, j)| j.status() == Status::Refused)
        .map(|(g, _)| format!("{}@{stem}", g.name))
        .collect();
    let clock = app.world().resource::<Clock>();
    let report = json!({
        "game_file": game_file,
        "preview_file": preview_file,
        "ensemble": { "perturb_ulps": PERTURB_ULPS, "files": &files[2..] },
        "kernel": kernel,
        "clip": preview.clip,
        "schedule": schedule.raw,
        "metres_per_unit": metres_per_unit,
        "keys": times.len(),
        "times_s": times,
        "bounds": {
            "p95_position_mm": P95_POSITION_MM_MAX,
            "p95_rotation_rad": P95_ROTATION_RAD_MAX,
            "floor_position_mm": FLOOR_POSITION_MM,
            "floor_rotation_rad": FLOOR_ROTATION_RAD,
            "envelope_share_max": ENVELOPE_SHARE_MAX,
        },
        "verdict": status.name(),
        "asserted": judged.len() - refused.len(),
        "refused": refused,
        "garments": garments.iter().zip(&judged).map(|(g, j)| g.report(mm, j)).collect::<Vec<_>>(),
        "step_ms": summary_ms(&clock.step_ms),
        "drive_ms": summary_ms(&clock.drive_ms),
        "step_and_drive_ms": summary_ms(&clock.step_ms.iter().zip(&clock.drive_ms).map(|(a, b)| a + b).collect::<Vec<_>>()),
    });
    std::fs::write(&out, serde_json::to_string_pretty(&report).unwrap())
        .map_err(|e| refuse("out_unwritable", format!("{out}: {e}")))?;
    if let Some(path) = args.get("bones") {
        let keys: serde_json::Map<String, Value> =
            garments.iter().flat_map(|g| g.keys().as_object().unwrap().clone()).collect();
        std::fs::write(path, serde_json::to_string(&json!({ "times_s": times, "bones": keys })).unwrap())
            .map_err(|e| refuse("out_unwritable", format!("{path}: {e}")))?;
    }
    for g in report["garments"].as_array().unwrap() {
        println!(
            "{}: {}, {} bones, position max {:.3} / P95 {:.4} mm (spread max {:.3}), rotation max {:.2e} / P95 {:.2e} \
             rad, {} of {} bone-frames over their bound, {} in the envelope (share {:.5}, max {ENVELOPE_SHARE_MAX})",
            g["name"].as_str().unwrap(),
            g["status"].as_str().unwrap(),
            g["bones"],
            g["position_mm"]["max"].as_f64().unwrap(),
            g["position_mm"]["p95"].as_f64().unwrap(),
            g["spread_position_mm"]["max"].as_f64().unwrap(),
            g["rotation_rad"]["max"].as_f64().unwrap(),
            g["rotation_rad"]["p95"].as_f64().unwrap(),
            g["over_bound_bone_frames"],
            g["bone_frames"],
            g["envelope_bone_frames"],
            g["envelope_share"].as_f64().unwrap(),
        );
        if g["status"] == "refused" {
            println!("  {RULE_ILL_CONDITIONED}; farthest frames, game and each member (mm):");
            for e in g["farthest_frames"].as_array().unwrap() {
                println!(
                    "    frame {} {}: game {:.3}, members {}",
                    e["frame"],
                    e["bone"],
                    e["game_mm"].as_f64().unwrap(),
                    e["members_mm"]
                );
            }
        }
    }
    println!("step + drive per frame: {}", report["step_and_drive_ms"]);
    println!(
        "asserted {}, refused {}: {}; verdict: {}",
        report["asserted"],
        refused.len(),
        refused.join(", "),
        status.name()
    );
    if status == Status::Refused {
        return Err(refuse(
            RULE_ILL_CONDITIONED,
            format!(
                "every garment of the clip spreads over the floor on more than {ENVELOPE_SHARE_MAX} of its \
                 bone-frames under float32-sized noise in the clip, so the preview is no reference for any of them \
                 and nothing is asserted"
            ),
        ));
    }
    Ok(report)
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw == ["ensemble"] {
        let seeds: Vec<u64> = ensemble_files("").into_iter().map(|(seed, _)| seed).collect();
        println!("{}", json!({ "perturb_ulps": PERTURB_ULPS, "seeds": seeds }));
        return ExitCode::SUCCESS;
    }
    let args: HashMap<String, String> = raw
        .iter()
        .map(|a| {
            let (k, v) = a.split_once('=').expect("key=value");
            (k.to_owned(), v.to_owned())
        })
        .collect();
    match run(&args) {
        Ok(report) if report["verdict"] == Status::Pass.name() => ExitCode::SUCCESS,
        Ok(_) => ExitCode::FAILURE,
        Err(refused) => {
            eprintln!("refused: {refused}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One bone over `frames` frames, the game at `game` mm and rotation 0, each member at `spread` mm.
    fn garment(game: &[f64], spread: &[f64], members: usize) -> (Frames, Vec<Frames>, Frames, Vec<Frames>) {
        let column = |v: &[f64]| v.iter().map(|&d| vec![d]).collect::<Frames>();
        let zeros = column(&vec![0.0; game.len()]);
        (column(game), vec![column(spread); members], zeros.clone(), vec![zeros; members])
    }

    fn judged(game: &[f64], spread: &[f64]) -> Judged {
        let (position, members, rotation, member_rotation) = garment(game, spread, PERTURB_SEEDS as usize);
        judge(&[
            Measure {
                game: &position,
                members: &members,
                scale: 1.0,
                floor: FLOOR_POSITION_MM,
                p95_max: P95_POSITION_MM_MAX,
            },
            Measure {
                game: &rotation,
                members: &member_rotation,
                scale: 1.0,
                floor: FLOOR_ROTATION_RAD,
                p95_max: P95_ROTATION_RAD_MAX,
            },
        ])
    }

    #[test]
    fn a_game_within_the_floor_passes_without_the_envelope() {
        let j = judged(&[0.01; 40], &[0.02; 40]);
        assert_eq!(j.status(), Status::Pass);
        assert_eq!((j.envelope, j.over_bound, j.bone_frames), (0, 0, 40));
    }

    #[test]
    fn an_event_over_the_floor_passes_only_inside_the_ensembles_spread() {
        // Enough frames that one enveloped bone-frame is within the share a garment may use.
        let frames = 2 * (1.0 / ENVELOPE_SHARE_MAX).ceil() as usize;
        let mut game = vec![0.01; frames];
        let mut spread = vec![0.02; frames];
        game[7] = 5.0;
        spread[7] = 6.0;
        let inside = judged(&game, &spread);
        assert_eq!(inside.status(), Status::Pass);
        assert_eq!((inside.envelope, inside.over_bound), (1, 0));
        spread[7] = 4.0;
        let outside = judged(&game, &spread);
        assert_eq!(outside.status(), Status::Fail);
        assert_eq!(outside.over_bound, 1);
        let (frame, _, which, distance, bound, members) = outside.worst.unwrap();
        assert_eq!((frame, which, distance, bound), (7, 0, 5.0, 4.0));
        assert_eq!(members, vec![4.0; PERTURB_SEEDS as usize]);
    }

    #[test]
    fn a_game_every_frame_of_which_is_within_its_bound_still_fails_on_its_p95() {
        // Every frame inside the floor, but the 95th percentile over the P95 bound.
        let j = judged(&[0.9 * FLOOR_POSITION_MM; 40], &[0.0; 40]);
        assert_eq!(j.over_bound, 0);
        const { assert!(FLOOR_POSITION_MM * 0.9 > P95_POSITION_MM_MAX) };
        assert_eq!(j.status(), Status::Fail);
    }

    /// One garment of `frames` bone-frames, `enveloped` of them with a spread over the floor, the game at `game` mm
    /// everywhere.
    fn spread_over(frames: usize, enveloped: usize, game: f64) -> Judged {
        let spread: Vec<f64> = (0..frames).map(|k| if k < enveloped { 2.0 } else { 0.0 }).collect();
        judged(&vec![game; frames], &spread)
    }

    #[test]
    fn a_garment_the_ensemble_spreads_over_on_too_many_bone_frames_is_refused_and_the_others_still_asserted()
    {
        let frames = 1000;
        let within = (ENVELOPE_SHARE_MAX * frames as f64).floor() as usize;
        assert_eq!(spread_over(frames, within, 0.01).status(), Status::Pass);
        let refused = spread_over(frames, within + 1, 5.0);
        assert_eq!(refused.status(), Status::Refused);
        // A refused garment, however far its game is, neither passes nor fails the clip; its neighbours decide.
        assert_eq!(
            verdict(&[spread_over(frames, 0, 0.01), spread_over(frames, within + 1, 5.0)]),
            Status::Pass
        );
        assert_eq!(
            verdict(&[spread_over(frames, 0, 5.0), spread_over(frames, within + 1, 0.01)]),
            Status::Fail
        );
        assert_eq!(verdict(&[refused]), Status::Refused);
    }

    #[test]
    fn a_game_far_from_a_well_conditioned_preview_fails_and_is_never_refused() {
        // The share is the reference's alone: a game off everywhere cannot make its garment refusable.
        let j = judged(&[50.0; 40], &[0.0; 40]);
        assert_eq!((j.envelope, j.status()), (0, Status::Fail));
    }
}
