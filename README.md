# bevy_drape

XPBD cloth for Bevy: the cape, skirt or dress of a glTF character hangs from the body and moves with it, by the same step
that the character's Python reference (`Ladvien/golem_mcp`, `golem_blender.dressing.xpbd`) runs when it judges the garment.

> ⚠️ **Vibe Coded.** Written by AI agents working from a human's direction, covered by tests rather than a line-by-line human review. Read the code before you rely on it for something you care about.

[![CI](https://github.com/dark-incorporated/bevy_drape/actions/workflows/ci.yml/badge.svg)](https://github.com/dark-incorporated/bevy_drape/actions/workflows/ci.yml)
[![licence](https://img.shields.io/badge/licence-MIT%20OR%20Apache--2.0-blue.svg)](#licence)

**Status:** new (0.1, not yet published) · Bevy 0.20 · MSRV 1.97.1

**Why:** a garment drafted in code is judged in Python before it ships, and has to hang the same way in the game. The
judge (the evaluator's `ClothSim`, in `float64`) and this crate are one algorithm, and the crate's tests replay the
judge's golden files to prove it. The plan is `docs/plans/cloth-simulation.md` in `Ladvien/golem_mcp`.

The crate has two layers. The **step** (`Rig`, `ClothSim`, `Pose`, `State`) is plain functions with no `App` in sight.
The **runtime** (`ClothPlugin`) reads the `DARKINC_xpbd_cloth` extension that `golem_mcp`'s `dress_character` writes into a
dressed GLB, poses the cloth from the spawned skeleton every frame, steps it, and writes the garment's mesh.

## Quick start (the runtime)

```rust,ignore
use bevy::prelude::*;
use bevy_drape::ClothPlugin;

App::new()
    .add_plugins((DefaultPlugins, ClothPlugin::default()))
    .add_systems(Startup, |mut commands: Commands, assets: Res<AssetServer>| {
        commands.spawn(WorldAssetRoot(assets.load(GltfAssetLabel::Scene(0).from_asset("dressed.glb"))));
    })
    .run();
```

That is all. A GLB without the extension loads as it always did. A GLB whose extension is malformed loads without its
cloth and logs one `error!` naming the cloth, the rule and the field (see [Refusals](#refusals)).

## What the plugin does

1. **At load** (`on_root` of Bevy's glTF extension hook): reads and checks the extension, takes its arrays from the GLB's
   BIN chunk, and compiles every cloth's rig. A file that breaks the specification is refused whole, by name.
2. **As each node is built** (`on_gltf_node`): marks each cloth's garment node with [`ClothNode`].
3. **When a scene is complete** (`on_scene_completed`): if the scene holds every cloth's node, puts a [`ClothCharacter`]
   on the scene's root entity. It is shared (`Arc`) between every spawn of the scene.
4. **Each frame, in `PostUpdate`, after `AnimationSystems` and before `TransformSystems::Propagate`**, in three sets:

   | Set | What it does |
   |---|---|
   | `ClothSystems::Build` | For a new `ClothCharacter`: finds each garment's `SkinnedMesh`, takes its inverse bind matrices and the CPU copy of the mesh, gives this instance its own copy of the mesh asset (two spawns of one file never share a write), takes the skin off the copy, and builds a [`ClothRuntime`] on the same entity. The cloth starts at the file's settled positions carried by the pose the skeleton is in. A scene that cannot be built gets a [`ClothRejected`] and one `error!`. |
   | `ClothSystems::Step` | Computes the world matrices of the skeleton and the garments from the *local* `Transform`s of every ancestor (the `GlobalTransform` is still last frame's), makes each joint's skinning matrix (`world * inverse bind`), and steps the stack by a whole number of 1/480 s substeps. |
   | `ClothSystems::Write` | Writes every garment's `POSITION`, `NORMAL` and `TANGENT` into its mesh asset. |

   Order your own systems against these sets to read or move the skeleton: whatever has moved the joints' `Transform`s
   before `Step` is what the cloth follows.

## The components

| Type | On | Meaning |
|---|---|---|
| [`ClothNode`]`(usize)` | each garment node's entity | the cloth's position in the file's list (`Reflect`, registered) |
| [`ClothCharacter`]`(Arc<ClothStack>)` | the scene root | the file's cloths, compiled (`Reflect`, opaque, registered) |
| [`ClothRuntime`] | the scene root, once built | the instance: [`stack()`](ClothRuntime::stack), [`meshes()`](ClothRuntime::meshes), [`substeps()`](ClothRuntime::substeps), [`failure()`](ClothRuntime::failure) |
| [`ClothRejected`]`(String)` | the scene root | why the scene's cloth could not be built; it is not tried again |

Resources: [`ClothSettings`]`{ timestep }` (set by the plugin) and [`ClothFaults`], the shared list of the refusals the
hook made (the log has the same lines; tests and tools read the list).

## Timestep

`ClothPlugin { timestep }`:

- **`ClothTimestep::Delta`** (default): the frame's delta time, in whole substeps of 1/480 s, the remainder carried to
  the next frame. A frame that owes more than [`MAX_CATCH_UP_SUBSTEPS`] (32, four frames at 60 Hz) drops the rest rather
  than race to catch up.
- **`ClothTimestep::Fixed(seconds)`**: that many seconds every frame, whatever the frame took. A recorded clip replays
  exactly. `Fixed(1.0 / 60.0)` is eight substeps a frame, which is exactly `ClothSim::step_frame`.

The substep is 1/480 s and the iterations are one, always: the golden files fix it, and a file that names another step
is refused.

## What the game must know

- **Units and space.** The cloth is simulated in **world space, in the file's length unit** (a golem GLB's unit is whatever
  the file was scaled to; its gravity is in the same unit). The file's `gravity` is taken as a world vector: a Y-up
  scene needs a file whose gravity points down Y, as `golem_mcp` writes it. A character moved through the world drags its
  cloth behind it.
- **No scale.** A skinning matrix whose columns are not 1 long (to `1e-3`) is refused, at load for the file's own
  skeleton and every frame for the spawned one. A scaled scene root or joint **stops the cloth** and logs one `warn!`;
  it steps again when the scale is gone.
- **The mesh.** The garment's `Mesh` asset must keep its CPU copy (`RenderAssetUsages::MAIN_WORLD`, which Bevy's glTF
  loader gives by default): the runtime rewrites it every frame and Bevy re-uploads it. The copy is made at build, so the
  glTF's own mesh is untouched.
- **Culling.** The garment gets `NoFrustumCulling` (its rest bounds are not its bounds once it swings).
- **The skeleton.** The hierarchy from the top of the scene to every joint and every garment must stay as it was at
  build; moving a joint's `Transform` is fine, reparenting it is not.
- **Normals and tangents.** Each vertex's authored normal (and tangent) is rotated by the rotation that takes its rest
  face-normal sum to its current one, so a hard edge the artist left stays hard and a seam does not open.
- **Not rendered here.** The tests are headless (`MinimalPlugins`), so they check what the plugin writes into the mesh
  asset, in world space, against the cloth's own state, not what a GPU draws.

## Refusals

A malformed extension is refused whole and by the writer's own rule names (`RULE_*` in `golem_mcp`'s
`cloth_export.py`): `too_many_particles` (2048 a cloth), `too_many_particles_in_character` (4096), `too_many_distance_constraints`
(16384), `too_many_bend_stencils` (8192), `too_many_capsules` (32), `too_many_cloths` (8), `too_many_layers_below` (4),
`skinning_matrix_not_unit_scale`, `joint_outside_skin`, `index_outside_its_array`, `negative_rest_length`,
`negative_inverse_mass`, `non_finite`, `missing_accessor`, `accessor_type_mismatch`, `accessor_not_in_the_glb_chunk`,
`accessor_is_sparse_or_strided`, `unknown_spec_version`, `solver_is_not_the_reference_step`, `rows_disagree`,
`rows_not_one_per_free_particle`, `colour_ends_invalid`, `backstop_cloth_not_inner`, `cloth_names_no_skin`,
`extension_required_not_used`. This reader adds two of its own: `malformed_extension` (the JSON is not the shape the
spec gives) and `garment_does_not_match_cloth` (the node is not a one-primitive mesh skinned by the cloth's skin, or the
binding lacks a row for a vertex). A rig the step cannot run is refused under the step's own `RigRule` name
(`zero_rest_length`, `tether_anchor_not_pinned`, ...). The log line is

```text
ERROR bevy_drape::gltf: broken.glb: DARKINC_xpbd_cloth is ignored: cloth "garment_0_cape": accessor_type_mismatch: particles.inverseMass: accessor 10 is Scalar of U32, expected Scalar of F32
```

## The step

- **The step.** Eight substeps of one coloured Gauss-Seidel pass at 480 Hz: predict, distance, bend, tethers, max
  distance, backstop, capsules, spheres, velocity. [`ClothSim::step_frame`] is one 60 Hz frame; [`ClothSim::step_substeps`]
  is any whole number of substeps; nothing allocates. The method is XPBD (DOI 10.1145/2994258.2994272) with small steps
  (10.1145/3309486.3340247), long range attachments (10.2312/SCA/SCA12/305-310) and Bergou's quadratic bend
  (10.2312/SGP/SGP06/227-230).
- **`f32` and `f64`.** The step is generic over [`Real`]. The game runs `f32`; `f64` is the reference's own precision.
- **Bit for bit.** In `f64` the step gives the Python reference's bits. That is possible because the step uses only
  `+ - * /` and `sqrt` (no `mul_add`, no trigonometry, no `exp`), writes every sum left to right, and solves the
  constraints in the order the rig stores them. The crate asks the compiler for nothing else; fast-math and
  `-C llvm-args=-fp-contract` must stay off.
- **The pose layer** (`skin::pose_layer`) is `golem_blender.dressing.xpbd.pose.pose_layer` in `f32`, summed in the
  reference's order: pins and backstop rows by linear blend skinning, normals as directions, capsule ends and sphere
  centres by their joint.
- **Cloths over cloths.** The cloths of a file are one stack (`ClothStack`), stepped inner first. A backstop row that
  names an inner cloth (`backstop.sim`) reads a triangle of that cloth's proxy before and after the window the inner
  cloth stepped, as the reference's `ClothStack` does.

```rust,ignore
use bevy_drape::{ClothSim, Pose, Rig, State};

let rig = Rig::new(arrays)?;              // `arrays: RigArrays<f32>`; a malformed rig is refused by name
let pose = Pose::zeros(&rig);             // the body's pins and colliders, in the cloth's model space
let mut state = State::at_rest(&rig);
let mut sim = ClothSim::new(rig);
// each 60 Hz frame, with the pose at its start and at its end:
sim.step_frame(&mut state, &pose, &pose)?;
```

## Cost

`cargo bench --bench runtime` (release), one character, one thread, per 60 Hz frame, on `big` (x86-64) with the fixtures:

| | stack (pose layer + step) | whole frame, plugin adds |
|---|---|---|
| cape, 204 particles | 0.19 ms | 0.22 ms |
| skirt, 392 | 0.45 ms | |
| skirt + cape, 596 | 0.65 ms | 0.92 ms |

"Plugin adds" is an `App::update()` with the plugin minus the same app without it: it includes the world matrices, the
CPU skin of the vertices the cloth does not place, normals, tangents and the write into the mesh asset (3393 + 204
vertices for the last row). It does not include the GPU upload, which a headless app has none of.
`cargo bench --bench step` prints the step alone for 196 to 3600 particles with every constraint type.

## Tests

`cargo nextest run` runs:

- `tests/golden.rs`: three golden files from `tests/golden/` (a patch hanging from swaying pins; a patch a capsule and a
  sphere push through; a patch with tethers, max distance and a backstop at work) through the step. `f64` equals the
  reference bit for bit (0.0); `f32` stays within 5e-4 m in the first 10 frames and 1e-4 m in the last 60, with the same
  colliders pushing on every frame (tolerances fixed before the first run, at the top of the file). It also pins each
  file's sha256 to the one `Ladvien/golem_mcp` wrote.
- `tests/rig.rs`: one case for each rule a rig can break.
- `tests/export.rs`: one case for each rule of the file format, by tampering with a fixture; the writer's names.
- `tests/skin.rs`: the pose layer, and a cape held outside a moving skirt only by reading it.
- `tests/app.rs`: a fixture loaded on a `MinimalPlugins` app; every vertex of the written mesh drawn where the cloth is,
  to 0.1 mm, as a particle, on a proxy triangle and by the CPU's skin; two spawns with their own meshes; a scaled scene.
- `tests/headless.rs`: 240 frames with no `WARN` and no `ERROR`. `tests/refusal.rs`: a malformed extension logs one
  `error!` naming the field, and the garment loads without cloth.

`cargo test --doc` runs the doctests, which nextest does not. `tests/fixtures/README.md` says where the two GLBs came from.

## Licence

MIT OR Apache-2.0, at your option. See `LICENSE-MIT` and `LICENSE-APACHE`.
