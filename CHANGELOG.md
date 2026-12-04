# Changelog

All notable changes to this crate are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **The runtime: `ClothPlugin`.** Reads the `DARKINC_xpbd_cloth` extension that `golem_mcp`'s `dress_character` writes into a dressed GLB, through Bevy 0.20's glTF extension hook (`on_root`, `on_gltf_node`, `on_scene_completed`), poses the cloth from the spawned skeleton every frame in `PostUpdate` (`ClothSystems::{Build, Step, Write}`, after `AnimationSystems` and before `TransformSystems::Propagate`), steps it, and writes the garment's `POSITION`, `NORMAL` and `TANGENT` into its mesh asset. Components `ClothNode`, `ClothCharacter`, `ClothRuntime`, `ClothRejected`; resources `ClothSettings`, `ClothFaults`; `ClothTimestep::{Delta, Fixed(seconds)}` with a fixed 1/480 s substep, an accumulator and `MAX_CATCH_UP_SUBSTEPS`. A malformed extension is refused whole by the writer's rule names, logged once with `error!` naming the cloth, the rule and the field, and the garment loads without cloth.
- **`export`:** the extension's reader (`export::read`), with the writer's limits and rule names; `skin`: the pose layer (`golem_blender.dressing.xpbd.pose.pose_layer` in `f32`); `stack`: `ClothStack`, the cloths of a file stepped inner first, with `backstop.sim` rows reading the cloth below (`golem_blender.dressing.xpbd.stack`).
- **`ClothSim::step_substeps`:** any whole number of 1/480 s substeps; `step_frame` is `step_substeps` of eight.
- **`Layer::pose`:** the body's pose at the end of the last window a cloth stepped (pin targets, backstop surface, capsule ends), for tests and tools.
- **`examples/render.rs` (feature `render`) and `examples/render_compare.py`:** draws a dressed GLB on a GPU with the plugin on or off, at two poses of one animated joint, and judges the frames against limits fixed before the first run.
- **`examples/dump.rs` and `examples/reference_compare.py`:** the plugin's particles over a motion, and golem's float64 reference over the same file and motion: they agree to 2.3e-5 file units after 120 frames, and neither puts a skirt or cape particle, render vertex or triangle inside the body at the end of a 50 degree spine turn.
- **Tests and fixtures:** `tests/{export,skin,app,headless,refusal}.rs`, two GLBs written by golem's own worker under `tests/fixtures/` (provenance in its README), and `benches/runtime.rs`: milliseconds per 60 Hz frame per character.

### Changed

- **Backstop rows read the body triangle they were drafted on (spec 2.0, `Ladvien/golem_mcp` #137).** A skin backstop row used to carry a point and a normal, each blended from joints; under a 50 degree twist of the spine the blended normal tilted off the body's (cosine 0.81 after the turn, 0.71 at the deepest row) and two skirt particles ended up to 1.5 mm inside the body. Now the row names a triangle of the body (`backstop.skin.corner`, the corners' barycentric `share` and the `standoff`), the pose layer skins its three corners (`backstop.surface.*`, each vertex once) and the plane is the posed triangle's: the point is the share of the corners plus the standoff along the triangle's unit normal (`pose::triangle_plane`; a triangle with no area in a pose is refused by name). Rows that read a cloth below use the same function. Each row is on the skin or reads a cloth (`backstop_rows_not_partitioned`). `skin::pose_layer` takes a `surface` scratch vector. The reader refuses spec 1.0 (`unknown_spec_version`). The two fixtures and the three goldens were rewritten by the new writer (the goldens differ by round-off, 1.7e-14 m at most).

- **The crate now depends on Bevy 0.20** (`bevy_asset`, `bevy_gltf`, `bevy_mesh`, `bevy_camera`, `bevy_log`, `bevy_world_serialization`, no default features). The step (`Rig`, `ClothSim`, `Pose`, `State`) uses none of it.

- **The XPBD cloth step as plain functions, generic over `f32` and `f64`.** `Rig::new(RigArrays)` validates a cloth once and refuses by the reference's rule names (`wrong_shape`, `colour_shares_particle`, `missing_tether`, ...); `ClothSim::new(rig)` compiles it; `ClothSim::step_frame(&mut State, &Pose, &Pose)` runs one 60 Hz frame of eight substeps (predict, distance, Bergou bend with the rest residual, tethers, max distance, backstop, capsules, spheres, velocity) and allocates nothing. `FrameReport` counts what each collider and limit did. There is no `App` and no dependency.
- **`tests/golden.rs`:** the three golden files written by `Ladvien/golem_mcp`'s `scripts/write_cloth_golden.py` (`dc2b703`), replayed in `f64` bit for bit and in `f32` within tolerances fixed before the first run, plus a test that pins each copy's sha256 to the reference's.
- **`tests/rig.rs`:** one case for each of the 23 rules a rig can break.
- **`benches/step.rs`:** milliseconds per 60 Hz frame from 196 to 3600 particles with every constraint type, `f32` and `f64`.
