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

The crate has three layers. The **step** (`Rig`, `ClothSim`, `Pose`, `State`) is plain functions with no `App` in sight.
The **kernel** (`kernel::Kernel`, with `surface`) steps the cloths of a character together, over poses the caller has
made, generic over `f32` and `f64`; the game's stack and the Python reference's evaluator are the same code in two
precisions. The **runtime** (`ClothPlugin`) reads the `DARKINC_xpbd_cloth` extension that `golem_mcp`'s `dress_character` writes into a
dressed GLB, poses the cloth from the spawned skeleton every frame, steps it, and drives the garment bones from the
cloth's particles, so Bevy's own GPU skinning draws the garment.

## Quick start (the runtime)

```rust,ignore
use bevy::gltf::GltfPlugin;
use bevy::prelude::*;
use bevy_drape::{ClothPlugin, GolemAttributes};

App::new()
    .add_plugins((DefaultPlugins.set(GltfPlugin::default().with_golem_attributes()), ClothPlugin::default()))
    .add_systems(Startup, |mut commands: Commands, assets: Res<AssetServer>| {
        commands.spawn(WorldAssetRoot(assets.load(GltfAssetLabel::Scene(0).from_asset("dressed.glb"))));
    })
    .run();
```

That is all. A GLB without the extension loads as it always did. A GLB whose extension is malformed loads without its
cloth and logs one `error!` naming the cloth, the rule and the field (see [Refusals](#refusals)).

`with_golem_attributes` registers the vertex attribute golem writes beside glTF's own, `_GOLEM_HM08` (each vertex's
index in MPFB2's base mesh, on the `Body`, `Teeth`, `Tongue` and `Lashes` of every character built by
`create_character_base` and every file made from it). golem's tools read it back from the files they return, so the
files keep it. Without the registration Bevy drops it and logs `Unknown vertex attribute _GOLEM_HM08` for each mesh
that has it; with it, the mesh holds it as `ATTRIBUTE_GOLEM_HM08` (`Float32`). Bevy gives its glTF loader the
attributes once, from the `GltfPlugin` the app is built with, so this is a method on that plugin, not something
`ClothPlugin` can do for you.

## Use a golem character in your game

The steps from a golem file to a character in your game whose cape and skirt move by the cloth. `examples/dressed_character.rs`
is this section as one program, with a headless mode that draws the clip and measures the cloth.

1. **Make the files in golem** (`Ladvien/golem_mcp`). `dress_character` writes the dressed GLB: the character, each garment
   skinned and textured, and for a cape or a skirt a grid of garment bones (`gb_<cloth>_...`) and the
   `DARKINC_xpbd_cloth` extension (4.3, the version this crate reads). `apply_animation` or `animate_mesh` puts a clip
   into a copy of it, keeping the extension and the bones, and names the clip. Take **that file**, the one `<name>.glb`;
   `<name>.preview.glb` beside it is for Blender (it holds the cloth already baked as keys and none of the extension), and a
   game does not need it. golem's README says what is in each file ("What a game receives").
2. **Add the dependencies.** Bevy 0.20 and this crate (not on crates.io yet, so from git). Both must be the same Bevy
   release line, `0.20`:

   ```toml
   [dependencies]
   bevy = "0.20.1"
   bevy_drape = { git = "https://github.com/dark-incorporated/bevy_drape" }
   ```

3. **Put the file where Bevy looks for assets**: `assets/walk.glb` next to `Cargo.toml`.
4. **Add the plugin and load the file** (the whole program, `src/main.rs`). `ClothPlugin` reads the extension as the file loads;
   the `GltfPlugin` setting registers golem's own vertex attribute, so Bevy does not warn about it on every mesh:

   ```rust,ignore
   use bevy::animation::{
       AnimationPlayer,
       graph::{AnimationGraph, AnimationGraphHandle},
   };
   use bevy::gltf::{Gltf, GltfAssetLabel, GltfPlugin};
   use bevy::prelude::*;
   use bevy::world_serialization::WorldAssetRoot;
   use bevy_drape::{ClothPlugin, GolemAttributes};

   const FILE: &str = "walk.glb";
   const CLIP: &str = "walk"; // the name apply_animation / animate_mesh gave the clip

   fn main() {
       App::new()
           .add_plugins((DefaultPlugins.set(GltfPlugin::default().with_golem_attributes()), ClothPlugin::default()))
           .add_systems(Startup, setup)
           .add_systems(Update, play)
           .run();
   }

   #[derive(Resource)]
   struct Character(Handle<Gltf>); // the file's clips, by name

   fn setup(mut commands: Commands, assets: Res<AssetServer>) {
       commands.insert_resource(Character(assets.load(FILE)));
       commands.spawn(WorldAssetRoot(assets.load(GltfAssetLabel::Scene(0).from_asset(FILE))));
       // a character of 1.7 m, in metres; the example frames any size
       commands.spawn((Camera3d::default(), Transform::from_xyz(0.0, 1.0, 4.0).looking_at(Vec3::new(0.0, 0.9, 0.0), Vec3::Y)));
       commands.spawn((DirectionalLight::default(), Transform::from_xyz(2.0, 4.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y)));
   }
   ```

5. **Play a clip.** Bevy puts an `AnimationPlayer` on the scene of a glTF that has animations. Give it a graph of the clip
   and loop it. You write nothing for the cloth: the plugin follows the skeleton the player moves (it runs after
   `AnimationSystems`) and drives the garment bones from the cloth, and Bevy's GPU skinning draws the garments:

   ```rust,ignore
   fn play(
       mut commands: Commands,
       character: Res<Character>,
       gltfs: Res<Assets<Gltf>>,
       mut graphs: ResMut<Assets<AnimationGraph>>,
       mut players: Query<(Entity, &mut AnimationPlayer), Without<AnimationGraphHandle>>,
   ) {
       let Some(gltf) = gltfs.get(&character.0) else { return };
       for (entity, mut player) in &mut players {
           let Some(clip) = gltf.named_animations.get(CLIP) else {
               error!("no clip {CLIP:?}; the file's clips are {:?}", gltf.named_animations.keys().collect::<Vec<_>>());
               return;
           };
           let (graph, node) = AnimationGraph::from_clip(clip.clone());
           commands.entity(entity).insert(AnimationGraphHandle(graphs.add(graph)));
           player.play(node).repeat();
       }
   }
   ```

6. **Run it** with `cargo run --release` from the project's folder (the first build compiles Bevy, several minutes; `cargo run`
   is what tells Bevy to look for `assets/` next to `Cargo.toml`, a built binary started from elsewhere looks next to
   itself). The cloth costs 1 to 2 ms of CPU a
   frame for a cape and a skirt on one thread ([Cost](#cost)), so debug builds are slow.
7. **See it without looking.** The example does the same and can also run headless, for a check or a CI job on a machine with
   a GPU (Metal on a Mac, Vulkan elsewhere): `out=<dir>` draws every 30th frame of the clip into PNGs and writes `hem_cloth.json`,
   how far each garment's hem has moved from the bind pose in every frame, in the pelvis's frame so that the walk itself is not
   counted. `cloth=0` is the control, plain skinning with the plugin off, run the same way:

   The example is a whole program, `examples/dressed_character.rs` of this repository (a git dependency's checkout holds it:
   `~/.cargo/git/checkouts/bevy_drape-*/*/examples/`). Copy it over a fresh project's `src/main.rs`, or run it from a clone:

   ```sh
   # in a project whose src/main.rs is the example, and whose Cargo.toml is the one above:
   cargo run --release -- glb=assets/walk.glb clip=walk                              # a window
   cargo run --release -- glb=assets/walk.glb out=frames positions=1                 # headless: frames and the hems
   cargo run --release -- glb=assets/walk.glb out=frames cloth=0 positions=1         # the control, plugin off

   # in a clone of this repository (`window` is this crate's feature for it: `render` and Bevy's winit backend):
   cargo run --release --features window --example dressed_character -- glb=walk.glb out=frames
   ```

   `yaw=90` looks from the side, where a cape swings; the frames' `every=` and the clip's `warmup=` are in the example's
   header.

**Units and space.** The cloth runs in world space in the file's own length unit, and the file's gravity is a world vector
pointing down Y: a golem file is Y-up, as glTF is, so your scene must be. A character the game moves through the world drags
its cloth. Put no scale on the character's root or on a joint: a scaled skeleton stops the cloth (one `warn!`, and it steps
again when the scale is gone), because the step's lengths mean metres only under a rigid skin. Move the character by its root
entity's `Transform` or by the clip's root motion, not by scaling.

**What is refused, and why.** Each of these is a named error in the log, and the character still loads, plainly skinned and
with no cloth:

| You did | Refused as | Why |
|---|---|---|
| Dressed with an older golem | `spec_version_superseded` | a file older than 4.3 lacks what the step reads (the ceiling, the tapered capsules, the garment bones); dress again |
| Keyed a garment bone in a clip you made | `garment_bone_keyed` | the cloth drives the bones, so a key would drive them twice; key the body's joints only |
| Loaded the Blender preview as the game file | no cloth (no extension in it) | the preview is the cloth's motion baked as keys, for Blender; the game file has the extension |
| Edited the file by hand | `accessor_not_in_the_glb_chunk`, `index_outside_its_array`, ... | the reader checks every array it reads, so a bad one is named, never guessed |

The full list is [Refusals](#refusals).

## What the plugin does

1. **At load** (`on_root` of Bevy's glTF extension hook): reads and checks the extension, takes its arrays from the GLB's
   BIN chunk, and compiles every cloth's rig. A file that breaks the specification is refused whole, by name.
2. **As each node is built** (`on_gltf_node`): marks each cloth's garment node with [`ClothNode`].
3. **When a scene is complete** (`on_scene_completed`): if the scene holds every cloth's node, puts a [`ClothCharacter`]
   on the scene's root entity. It is shared (`Arc`) between every spawn of the scene.
4. **Each frame, in `PostUpdate`, after `AnimationSystems` and before `TransformSystems::Propagate`**, in three sets:

   | Set | What it does |
   |---|---|
   | `ClothSystems::Build` | For a new `ClothCharacter`: finds each garment's `SkinnedMesh` (the file's one cloth skin: the body's joints, then each cloth's garment bones), takes its inverse bind matrices, finds the entity of each garment bone (`bones.node`), and builds a [`ClothRuntime`] on the same entity. The cloth starts at the file's settled positions carried by the pose the skeleton is in. The mesh asset is not copied or touched. A scene that cannot be built gets a [`ClothRejected`] and one `error!`. |
   | `ClothSystems::Step` | Computes the world matrices of the skeleton and the garments from the *local* `Transform`s of every ancestor (the `GlobalTransform` is still last frame's), makes each body joint's skinning matrix (`world * inverse bind`), and steps the stack by a whole number of 1/480 s substeps. |
   | `ClothSystems::Drive` | Drives every garment bone from the particles (spec 4.0, "The garment bones"): its rotation is the best rigid fit of its stencil's offsets now to their offsets at the draft (shape matching, [Bender et al. 2014](https://doi.org/10.1111/cgf.12346); solved as Horn's quaternion eigenproblem, [Horn 1987](https://doi.org/10.1364/JOSAA.4.000629)), in `f64`; its skinning matrix is `[R \| p - R b]` (`p` its particle, `b` its bind position); the bone's local `Transform` is that matrix times the bind pose, under its parent's world. Bevy's `TransformSystems::Propagate` and its skinning do the rest, on the GPU. |

   The CPU writes no vertex: per frame the plugin touches one `Transform` a bone (79 for the cape fixture, 163 for the
   skirt and cape) where it used to rewrite every render vertex's `POSITION`, `NORMAL` and `TANGENT` (3,597 for the
   skirt and cape) and re-upload the mesh.

   Order your own systems against these sets to read or move the skeleton: whatever has moved the joints' `Transform`s
   before `Step` is what the cloth follows.

## The components

| Type | On | Meaning |
|---|---|---|
| [`ClothNode`]`(usize)` | each garment node's entity | the cloth's position in the file's list (`Reflect`, registered) |
| [`ClothCharacter`]`(Arc<ClothStack>)` | the scene root | the file's cloths, compiled (`Reflect`, opaque, registered) |
| [`ClothRuntime`] | the scene root, once built | the instance: [`stack()`](ClothRuntime::stack), [`bones()`](ClothRuntime::bones) (each garment bone's cloth, index and entity), [`substeps()`](ClothRuntime::substeps), [`failure()`](ClothRuntime::failure) |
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

The substep is 1/480 s and the passes are one, always (a pass is a forward and a backward sweep of the colours): the golden files fix it, and a file that names another step
is refused.

## What the game must know

- **Units and space.** The cloth is simulated in **world space, in the file's length unit** (a golem GLB's unit is whatever
  the file was scaled to; its gravity is in the same unit). The file's `gravity` is taken as a world vector: a Y-up
  scene needs a file whose gravity points down Y, as `golem_mcp` writes it. A character moved through the world drags its
  cloth behind it.
- **No scale.** A skinning matrix whose columns are not 1 long (to `1e-3`) is refused, at load for the file's own
  skeleton and every frame for the spawned one. A scaled scene root or joint **stops the cloth** and logs one `warn!`;
  it steps again when the scale is gone.
- **The garment bones are the cloth's.** Each cloth's `gb_` bones are driven every frame; a clip that keys one is
  refused at load (`garment_bone_keyed`), because it would fight the cloth. Animate the body's joints only.
- **Culling.** The garment is an ordinary skinned mesh: Bevy's glTF loader (its default
  `GltfSkinnedMeshBoundsPolicy::Dynamic`) gives it per-joint bounds and refits its `Aabb` from its joints every frame,
  the garment bones included, so a swinging cape is culled where it is, not where it was drafted.
- **The skeleton.** The hierarchy from the top of the scene to every joint, garment bone and garment must stay as it was
  at build; moving a body joint's `Transform` is fine, reparenting it is not.
- **Skinning, not the cloth's surface.** Bevy blends each vertex from up to four bones (linear blend skinning), so the
  drawn garment is the bones' approximation of the cloth, not the particles themselves: on the fixtures, over a 50
  degree spine turn, within the budget golem drafts the bones for (see [Garment bones](#garment-bones)). The particles
  remain exact in [`ClothRuntime::stack`].
- **Rendering.** The tests are headless (`MinimalPlugins`): they check the matrices Bevy skins with (each joint's
  `GlobalTransform` times its inverse bind matrix) against the cloth's own state. A GPU draws it in `examples/render.rs`
  (see [Render check](#render-check)).

## Refusals

A malformed extension is refused whole and by the writer's own rule names (`RULE_*` in `golem_mcp`'s
`cloth_export.py`): `too_many_particles` (2048 a cloth), `too_many_particles_in_character` (4096), `too_many_distance_constraints`
(16384), `too_many_bend_stencils` (8192), `too_many_capsules` (32), `capsule_end_sphere_inside_other` (a capsule
whose radii differ by its length or more), `too_many_cloths` (8), `too_many_layers_below` (4),
`skinning_matrix_not_unit_scale`, `joint_outside_skin`, `index_outside_its_array`, `negative_rest_length`,
`negative_inverse_mass`, `non_finite`, `missing_accessor`, `accessor_type_mismatch`, `accessor_not_in_the_glb_chunk`,
`accessor_is_sparse_or_strided`, `unknown_spec_version`, `solver_is_not_the_reference_step`, `rows_disagree`,
`rows_not_one_per_free_particle`, `colour_ends_invalid`, `backstop_cloth_not_inner`, `backstop_rows_not_partitioned`,
`cloth_names_no_skin`,
`extension_required_not_used`, `backstop_surface_missing`, `surface_skin_differs`, `surface_not_read_by_any_cloth`,
`surface_too_big`, `negative_standoff`, `surface_constant_invalid`, `surface_triangles_invalid`, the ceiling's
`ceiling_on_pinned_particle` and `ceiling_without_backstop` (spec 4.3), `spec_version_superseded` (1.0 to 4.2), and
the garment bones' `bone_stencil_over_limit` (24 particles a stencil),
`bone_stencil_malformed` (fewer than 2, its own particle, or padding that is not the spec's),
`bone_node_not_in_skin`, `bone_node_repeated`, `cloth_skin_over_joint_limit` (256 joints, Bevy's `MAX_JOINTS`). This
reader adds three of its own: `malformed_extension` (the JSON is not the shape the
spec gives), `garment_does_not_match_cloth` (the node is not a one-primitive mesh skinned by the cloth's skin, or the
binding lacks a row for a vertex) and `garment_bone_keyed` (an animation channel targets a garment bone). A pin,
capsule, sphere or skin-surface vertex weighted to a garment bone is `joint_outside_skin`: those are posed from the
body. A rig the step cannot run is refused under the step's own `RigRule` name
(`zero_rest_length`, `tether_anchor_not_pinned`, ...); a ceiling with no triangles is `ceiling_surface_missing`,
refused when the stack is built (`Kernel::new`). The log line is

```text
ERROR bevy_drape::gltf: broken.glb: DARKINC_xpbd_cloth is ignored: cloth "garment_0_cape": accessor_type_mismatch: particles.inverseMass: accessor 10 is Scalar of U32, expected Scalar of F32
```

## The step

- **The step.** Eight substeps of one coloured, symmetric Gauss-Seidel pass at 480 Hz: predict, distance and bend (each colour
  forward and then back), tethers, max distance, backstop, ceiling, capsules, spheres, velocity. The pass is symmetric because a
  one-way sweep is not self-adjoint and gained energy on a short hanging tube (`golem_mcp` issue 370; `src/step.rs` has the
  measurements and sources, `tests/tube.rs` the repro). [`ClothSim::step_frame`] is one 60 Hz frame; [`ClothSim::step_substeps`]
  is any whole number of substeps; nothing allocates. The method is XPBD (DOI 10.1145/2994258.2994272) with small steps
  (10.1145/3309486.3340247), long range attachments (10.2312/SCA/SCA12/305-310) and Bergou's quadratic bend
  (10.2312/SGP/SGP06/227-230). A capsule is tapered (spec 4.2, `golem_mcp` issue 241): the hull of a sphere at each end,
  each its own radius (`radiusA`, `radiusB`), an edge of a sphere-mesh (Thiery, Guy and Boubekeur,
  10.1145/2508363.2508384); golem fits a hand as four of them, the fingers' and the thumb's, where round capsules
  stood 25 to 63 mm off the palm. Equal radii make a round capsule, to the bit.
- **`f32` and `f64`.** The step is generic over [`Real`]. The game runs `f32`; `f64` is the reference's own precision.
- **Bit for bit.** In `f64` the step gives the Python reference's bits. That is possible because the step uses only
  `+ - * /` and `sqrt` (no `mul_add`, no trigonometry, no `exp`), writes every sum left to right, and solves the
  constraints in the order the rig stores them. The crate asks the compiler for nothing else; fast-math and
  `-C llvm-args=-fp-contract` must stay off.
- **The pose layer** (`skin::pose_layer`, `skin::pose_surface`) is `golem_blender.dressing.xpbd.pose.pose_layer` in
  `f32`, summed in the reference's order: pins by linear blend skinning, capsule ends and sphere centres by their
  joint. The file holds the skin surface (the body and the skinned layers below the cloths) once; `pose_surface` skins
  every vertex of it once a frame.
- **The skin pick** (`surface`, driven by `ClothStack`). A backstop row on the skin names no triangle. Each solver
  frame the stack poses the surface at the frame's end, finds the triangles whose distance to the particle's position at
  the frame's start is within `pickBand` of the nearest (exact: a bounding volume tree with branch and bound, among the
  first `surfaceTriangles` triangles, the layers beneath the cloth), weighs each by the smoothstep of how far inside the
  band it is, and makes the plane from their planes (each at its closest point, moved out by the standoff along the
  barycentric blend of the area-weighted vertex normals): its normal is the weighted mean of their normals, and its point
  the weighted mean of their points moved along that normal so that it stands the standoff off a groove's walls (spec
  4.1: the offset `d = m + max(0, max_i w_i (d_i - m))` of where the line from the particle along the normal meets each
  candidate's plane, `golem_mcp` issue 321; until 4.0 the mean point stood up to 2.8 standoffs off an armpit). The
  start plane is the same triangles and weights on the surface at the frame's start. The plane is continuous in the
  particle's position, so a cloth held against two triangles that are nearly as far cannot cycle between them. So a
  sleeve that swings into a cape is found wherever it started. A triangle with no area in a pose is refused
  (`ClothError::Pick`), not skipped. The specification is the reference's README (`golem_mcp`, "The plane a skin row
  reads"). A row that reads a cloth below takes the plane over that cloth's triangle, as before.
- **The ceiling (spec 4.3, `Ladvien/golem_mcp` issue 327).** A skinned layer worn over a simulated cloth (a belt over a
  dress, boots over trousers) is a surface the cloth stays inside: before 4.3 nothing held the cloth under it, and a
  dress crossed its belt. The file names, per cloth, the free particles a later skinned layer covers
  (`ceiling.particle`, each with a backstop row), each one's standoff (`ceiling.standoff`) and that layer's surface
  (`ceiling.surface`: vertices skinned like the skin surface's, triangles wound **inward**). Each solver frame a
  ceiling row is picked and planed on that surface exactly as a skin row is on the skin, at its standoff: with the
  winding reversed the inside of a cuff is a groove, which the groove offset reads as it reads an armpit, so the plane
  stands the standoff inside the layer and its normal points into the layer's inside. Step 6b puts a particle outside
  that plane back onto it, after the backstop, so where the two planes still cross the layer worn over the cloth wins.
  Where the backstop and the ceiling leave a particle less room than their two standoffs, both standoffs are
  multiplied by `k = clamp(room / (s_b + s_c), 0, 1)` (`kernel::pinch_share`, the reference's `pinch_share` in the same
  operations), so the two planes meet and the particle rests between the surfaces; `Layer::ceiling_report` counts the
  rows pinched and those with no room at all. The skinned part of a simulated layer is no ceiling.
- **One stack, two precisions.** `kernel::Kernel<T, C>` is the stack's step: the skin pick, the reads of an inner
  cloth's triangle at both ends of the window, and the step, over the poses the caller writes into each layer (`prev`,
  `next`) and the two ends of the skin surface. It is generic over `Real` and has no engine in it. `ClothStack` is the
  game's: the file's cloths in the kernel's terms, and `skin::pose_layer` in `f32` to make the poses from a skeleton's
  matrices. A caller with its own poses (an evaluator in `f64`, a binding) builds a `Kernel<f64, _>` and writes them.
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

## Features

| feature | default | what it turns on |
|---|---|---|
| `bevy` | yes | the engine: `ClothPlugin`, the glTF reader (`export`), the pose layer (`skin`) and the game's stack (`stack`) |
| `render` | no | what `examples/render.rs` draws with (implies `bevy`) |
| `window` | no | what `examples/dressed_character.rs` opens a window with: `render` and Bevy's winit backend |

`default-features = false` leaves the step, `kernel` and `surface`, with no dependency at all: a library that runs the
cloth in `f64` (an evaluator, a Python binding) builds in seconds, not with the engine. The tests that need the engine
(`app`, `export`, `headless`, `refusal`, `skin`) are `required-features = ["bevy"]`; `golden`, `pick`, `rig` and `kernel`
run without it.

## Helper bones (plate pauldrons)

A golem file that dresses a character in plate pauldrons holds `DARKINC_helper_bones` 1.0 (`Ladvien/golem_mcp` issue 280): each lame is skinned rigidly to a *helper bone*, a node that is a child of the body's Arm joint and a joint of the garment's skin, and the helper's motion is a fixed blend of the Shoulder's and the Arm's. The plugin computes it every frame, after animation and before the skin is drawn (`HelperSystems::{Build, Refresh, Drive}`, ordered before `ClothSystems::Build` and `TransformSystems::Propagate`), so the lames follow the shoulder's skin where the skin turns as the Shoulder and the Arm do together, and are never rigid on the Arm alone.

- **It runs whenever the file has the extension, with or without a cloth.** `ClothPlugin` adds `HelperBonesPlugin`; a game that wants only the helpers adds `HelperBonesPlugin` itself. A file with plate and no cape has no `ClothRuntime` and a `HelperRuntime`.
- **The formula** is the one in golem's README ("The `DARKINC_helper_bones` extension"): with `G` a driver's global matrix relative to the skinned mesh's node and `IBM` its inverse bind matrix, `Q = rot(G) rot(IBM)` (the rotations with their scale taken out), `R = slerp(Q_shoulder, Q_arm, blend)` the short way, `c = (1 - blend) G_s IBM_s p + blend G_a IBM_a p` for the pivot `p`, and the helper's global matrix is `[R | c]`. `helper_global` is that in `f32`; `tests/helpers.rs` replays `tests/golden/helper_bones_golden.json`, which golem's reference (`golem_blender.dressing.helpers.helper_globals`) wrote from a body's pose over reach, hang, turn and walk frames and two constructed ones, to the tolerance the file states.
- **The helper's node hangs from the Arm**, so a viewer that does not know the extension draws each lame rigid on the Arm, as a file without helper bones does.
- **A scene the helpers cannot run on** is refused once, with `error!`, by rule and helper (`ClothFaults`, `HelperRejected`): a node that is not a child of its second driver, a driver that is not a joint of its skin, a blend outside [0, 1].

## Garment bones

`examples/dump.rs` writes, for every frame, the particles and the matrices Bevy's skin draws each garment with (each
joint's `GlobalTransform` times its inverse bind matrix, after propagation). `tests/bones_parity.py`, written apart from
the Rust in numpy, drives every bone again from the file's `bones` block with the spec's singular value decomposition
(the crate solves Horn's eigenproblem instead) and compares. Each fixture, 30 frames at rest and then the spine turned
50 degrees about Y over 120 frames at a fixed 1/60 s (121 frames recorded), on `big`:

```sh
cargo run --release --example dump -- glb=tests/fixtures/skirt_cape.glb out=/tmp/skirt_cape.json bone=mixamorig:Spine axis=y deg=50 frames=120 settle=30
python3 tests/bones_parity.py tests/fixtures/skirt_cape.glb /tmp/skirt_cape.json
```

| Cloth (fixture) | Bones | Bone matrices, worst: translation / rotation (limit 1e-5, 1e-5 rad) | Skinned vertices, worst (limit 1e-5) | Skinned vs the old CPU rewrite: P95 / worst |
|---|---|---|---|---|
| `garment_0_cape` (`cape`) | 79 | 5.96e-7 / 2.50e-7 rad | 1.62e-7 | 0.41 / 1.14 mm |
| `garment_0_skirt` (`skirt_cape`) | 112 | 4.19e-7 / 3.00e-7 rad | 1.30e-7 | 0.95 / 5.54 mm |
| `garment_1_cape` (`skirt_cape`) | 51 | 5.55e-7 / 2.27e-7 rad | 1.54e-7 | 0.29 / 1.54 mm |
| `garment_2_cape` (`traveller`) | 51 | 5.93e-7 / 2.13e-7 rad | 1.60e-7 | 0.37 / 1.23 mm |

The deviations are in file units (the fixtures' unit is the dressing's metre times 0.55, so the skirt's worst is
10.1 mm of the dressing). The last column compares each vertex the cloth places (a particle, or a proxy triangle's
point plus its offset along the unit normal: where the CPU used to write it) with where the bones skin it, over all 121
frames; golem drafts the bones for a 95th percentile of 4 mm and a worst of 15 mm. It is reported, not tuned. The
parity is `f32` against `f64`: the bones are fit in `f64` and Bevy's matrices are `f32`.

## Game parity with golem's preview

golem bakes a preview of every animated dressed file (`<name>.preview.glb`): its own `f64` solve of the same kernel,
the garment bones keyed at 60 Hz, for Blender, which cannot run the cloth. `examples/parity.rs` checks that a game shows
what that preview shows (`Ladvien/golem_mcp` #279). It plays the game file headless with the plugin and Bevy's
`AnimationPlayer`, replays the preview's stated schedule (the bind-pose ramp and the lead-in cycles), and compares
every garment bone, frame by frame, with the preview's keys. It refuses a preview that another bevy_drape commit
solved.

The bounds are per garment and clip:

- The 95th percentile over every bone and frame is at most 0.5 mm and 5e-3 rad.
- Every bone-frame is within 1 mm and 1e-2 rad, or within the preview's own spread where that is larger. The spread
  is the largest distance of the preview from four members of its conditioning ensemble. golem bakes each member with
  its drive moved by K = 26 float32 ulps per joint-matrix entry. K is measured: the smallest K whose spread reaches
  the game's P95 on the walk, for every garment.
- A garment whose spread is over the floor on more than 1% of its bone-frames is refused for that clip as
  `reference_ill_conditioned` and is not asserted. That share is read from the preview and its ensemble alone, never
  from the game.

```sh
cargo run --release --example parity -- glb=walk_turn.glb out=parity.json   # the preview and its ensemble beside it
cargo run --release --example parity -- ensemble                            # K and the seeds golem must bake
```

Measured on bmb at f9abc2f, with golem 0.32.0's `scripts/game_parity.py` fixtures (golem pins this commit). walk is the
benchmark's walk, as a loop. walk_turn is a one-shot that turns 150 degrees in 0.57 s. The game's distance from the
preview:

| Body, garment | Clip | Position P95 / max (mm) | Rotation P95 (rad) | Envelope share | Verdict |
|---|---|---|---|---|---|
| regular_female, skirt | walk | 0.0072 / 0.020 | 5.8e-5 | 0 | pass |
| regular_female, cape | walk | 0.0139 / 0.032 | 9.7e-5 | 0 | pass |
| regular_female, skirt | walk_turn | 0.0077 / 0.035 | 6.4e-5 | 0 | pass |
| regular_female, cape | walk_turn | 0.0110 / 0.040 | 9.0e-5 | 0 | pass |
| regular_male, skirt | walk | 0.0067 / 0.018 | 5.4e-5 | 0 | pass |
| regular_male, cape | walk | 0.0119 / 0.026 | 6.7e-5 | 0 | pass |
| regular_male, skirt | walk_turn | 0.0069 / 0.031 | 5.5e-5 | 0 | pass |
| regular_male, cape | walk_turn | 0.0132 / 0.043 | 9.3e-5 | 0 | pass |
| nora, cape | walk | 0.0077 / 0.016 | 6.7e-5 | 0 | pass |
| nora, cape | walk_turn | 0.0154 / 0.035 | 1.1e-4 | 0 | pass |
| theo, cape | walk | 0.0106 / 0.021 | 1.0e-4 | 0 | pass |
| theo, cape | walk_turn | 0.0158 / 0.098 | 1.2e-4 | 0 | pass |

Every garment-clip is asserted; none is refused. At 0f95fd0, with golem's fixtures of that day, the regular_female cape
on walk_turn was refused: its corner bone snapped in the turn, in the game at frame 288 (10.7 mm from the preview) and
in the ensemble at frames 290-294 (14-32 mm, by seed), so the preview did not pin the snap's timing down. At f9abc2f it
no longer snaps (envelope share 0, max 0.040 mm). golem's release check now expects no refused garment-clip.

## Cost

`cargo bench --bench runtime` (release), one character, one thread, per 60 Hz frame: the median and the 95th percentile
of 1,080 frames after 60 warm-up frames, the median of three runs, on `big` (x86-64, 24 threads, load average 3.6 to 4.4
from other jobs) with the 4.0 fixtures:

| | particles | skin rows | skin surface: vertices / triangles | stack (pose layer, pick, step): median / P95 | bones fit | whole frame, plugin adds: median / P95 | of it, `Drive` |
|---|---|---|---|---|---|---|---|
| cape, 79 bones | 317 | 243 | 6,066 / 12,128 | 0.96 / 1.04 ms | 0.069 ms | 1.05 / 1.13 ms | 0.078 ms |
| skirt, 112 bones | 392 | 364 | 9,381 / 12,269 | 1.14 / 1.18 ms | 0.097 ms | | |
| skirt + cape, 163 bones | 596 | 479 | 9,381 / 12,269 | 1.60 / 1.65 ms | 0.141 ms | 1.75 / 1.83 ms | 0.167 ms |
| traveller's cape, 51 bones | 204 | 137 | 12,846 / 25,329 | 1.19 / 1.46 ms | 0.044 ms | 1.25 / 1.51 ms | 0.053 ms |

"Plugin adds" is an `App::update()` with the plugin minus the same app without it. "Of it, `Drive`" is the plugin
minus the plugin with `ClothSystems::Drive` never run (medians): the fit, the `Transform` writes and their propagation.

**What the stack's cost scales with.** Timed piece by piece on the skirt and cape (the pieces add up to the stack):

- **The skin pick, about half.** Every frame, each skin row finds the triangles of the posed skin surface nearest its
  particle, exactly, by a walk of the bounding volume tree: 1.7 to 2.1 µs a row on the 12k-triangle fixtures and 4.6 µs
  on the traveller's 25k triangles, because the walk meets every triangle about as near the particle as the nearest
  one (18 to 52 of them) and a finer surface has more of them. Then each row blends its candidates' planes at the
  window's two ends (about 8%). So: skin rows, times the surface's density near the cloth.
- **The substeps, about a quarter.** Eight a frame, each over every constraint and every capsule-particle pair (28
  capsules here: 14,056 pairs for the skirt and cape, about 0.17 ms of it).
- **Posing the skin surface and refitting its tree, about an eighth:** every vertex and triangle of the surface each
  frame, whatever the cloth covers (0.2 ms at 12k triangles, 0.45 ms at the traveller's 25k).

The figures this section gave before spec 3.0 (0.19 ms for a 204-particle cape, 0.65 ms for the 596-particle skirt and
cape) were measured at `4b6042e` (spec 1.0), when a skin backstop row's plane was skinned from the joints and nothing
was picked. From `8935da7` (spec 3.0) every skin row picks on the skin surface every frame, and at `3a19c18` the same
596 particles took 2.9 ms. Nearly half of that was waste: the pick walked the tree twice a row, the blend recomputed
each vertex normal for every candidate on both poses, and every particle was tested against every capsule. Those are
gone (the same bits: the goldens and a hash of every state and plane over 1,200 frames are unchanged); on these
fixtures, back to back, the stack went from 1.71 / 1.87 ms (median / P95) to 0.96 / 1.04 ms for the cape, 2.85 / 2.95
to 1.60 / 1.65 ms for the skirt and cape, and 1.90 / 2.43 to 1.19 / 1.46 ms for the traveller's cape
(`dark-incorporated/bevy_drape` issue 11).

The CPU rewrite the bones replaced (`ClothSystems::Write`: `main` at `3a19c18` with its spec version set to 4.0, so that
it reads these files and leaves the bones at bind; best of 9 runs of 120 frames, before the pick was made cheaper)
took 0.002 to 0.022 ms for the cape (317 vertices, every one a particle), 0.26 to 0.28 ms for the skirt and cape (3,597
vertices, 2,916 on proxy triangles) and 0.006 to 0.016 ms for the traveller's cape, against 0.078, 0.155 and 0.046 ms
for `Drive` measured the same way. So the bones cost a cape about 0.06 ms more of CPU a frame and save the skirt and
cape about 0.11 ms. Neither figure counts the GPU: the rewrite also re-uploaded every written mesh each frame, which
the bones do not, and Bevy's skinning now draws the garment.
`cargo bench --bench step` prints the step alone for 196 to 3600 particles with every constraint type, and then the
stack's step (`Kernel`) on the same patch with every backstop row on a skin surface, without and with a ceiling (spec
4.3) on every free particle: both surfaces flat grids of 1 cm cells, 3 cm behind and in front of the cloth, written and
refitted every frame. On `big` (load average about 7), the best of 9 runs of 60 frames, `f64` (golem's evaluator
solves a lane in `f64`) / `f32`, per 60 Hz frame:

| particles | without a ceiling | with a ceiling on every free particle | the ceiling adds, per ceiling row |
|---|---|---|---|
| 196 (182 free) | 0.629 / 0.618 ms | 1.443 / 1.496 ms | 4.47 / 4.82 µs |
| 384 (360 free) | 1.264 / 1.246 ms | 2.902 / 2.993 ms | 4.55 / 4.85 µs |
| 1,728 (1,680 free) | 5.890 / 5.830 ms | 13.680 / 14.708 ms | 4.64 / 5.28 µs |

A ceiling row costs about 1.3 skin rows (a skin row is 3.5 µs here, its share of the step included): a pick on the ceiling, and at each end of the window three more
blended planes (the backstop's and the ceiling's at standoff 0 for the pinch rule, and the ceiling's at its share of
the standoff); the figure includes posing and refitting a ceiling surface as large as the skin surface. A cloth pays
it only for the particles a later layer covers (a belt's band of a dress); a cloth with no ceiling runs the same
operations as before 4.3.

## Tests

`cargo nextest run` runs:

- `tests/golden.rs`: four golden files from `tests/golden/` (a patch hanging from swaying pins; a patch a capsule and a
  sphere push through; a patch with tethers, max distance and a backstop at work; a patch between a body plane and a
  V-shaped ceiling plate, where the pinch rule shares the room) through the step. `f64` equals the reference bit for bit
  (0.0); `f32` stays within 5e-4 m in the first 10 frames and 1e-4 m in the last 60, with the same colliders pushing on
  every frame (tolerances fixed before the first run, at the top of the file). The stack kernel replays each file again
  from the surfaces it carries (the skin's and the ceiling's, posed), picking every row itself, and makes every plane
  and position bit for bit. It also pins each file's sha256 to the one `Ladvien/golem_mcp` wrote.
- `tests/pick.rs`: the two pick goldens (a sleeve swept through a layer of cloth; two non-adjacent triangles a few micrometres apart in distance) and a prefix case, replayed in `f64` bit for bit and in `f32` (same face, plane within tolerance), and the refusal of a surface with a triangle of no area.
- `tests/rig.rs`: one case for each rule a rig can break, and for each the stack refuses when it is built
  (`ceiling_surface_missing`, a ceiling triangle outside its vertices or naming one twice, a ceiling row whose backstop
  row reads nothing); a test that the two tables name every rule.
- `tests/export.rs`: one case for each rule of the file format, by tampering with a fixture; the writer's names.
- `tests/skin.rs`: the pose layer; a cape held outside a moving skirt only by reading it; and single joints turned one at a time (a shoulder, the spine, each thigh) with the pins, capsule ends, backstop rows (each row's plane against a brute-force nearest triangle over the independently posed surface, written in the test, in `f64`, with the same quantum) and the body-weighted vertices of the garment, drawn through Bevy's own skinning matrices, compared with a linear-blend skin written in the test from the GLB's own `JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices` and node tree, to 1e-4 (a wrong joint or bind matrix fails it).
- `tests/app.rs`: a fixture loaded on a `MinimalPlugins` app, the skeleton swayed; for every garment bone, Bevy's skinning
  matrix (`GlobalTransform` times inverse bind) carries its bind position onto its particle to 1e-5 and is a rotation
  to 1e-5; every garment vertex Bevy's skin draws, against where the binding puts it, within golem's bone budget (95th
  percentile 4 mm, worst 15 mm); the mesh asset not copied and not written; two spawns that drive their own bones; a
  scaled scene.
- `tests/headless.rs`: 240 frames of each fixture with no `WARN` and no `ERROR`. `tests/refusal.rs`: a malformed extension logs one
  `error!` naming the field, and the garment loads without cloth. `tests/golem_attributes.rs`: a fixture given
  `_GOLEM_HM08` loads with no `WARN` and the ids in its mesh when the plugin is given `with_golem_attributes`, and with
  Bevy's warning when it is not.

## Render check

`examples/render.rs` (feature `render`, not part of CI: it needs a GPU) draws a dressed GLB offscreen with `DefaultPlugins`,
with the plugin on or off, at two poses of one animated joint, and writes PNGs. `examples/render_compare.py` judges them
against limits written at the top of the file. What it was run on, once, on the Metal Mac (Apple M4 Pro), at Bevy 0.20.1,
with spec 3.0, when the CPU rewrote the garment's vertices (not run again since the garment bones: it needs the Mac's GPU),
with the `skirt_cape` fixture with its body (`tests/fixtures/make_fixture.py` writes it; the fixture here has no body mesh),
the spine turned 50 degrees about Y over 120 frames at a fixed 1/60 s, seen from 30 and 150 degrees round from the front:

| View | Garment area, on / off | Mask overlap (IoU) | Centroid apart | Pixels no garment touches that differ | CPU-skinned waist, mean / p99 difference |
|---|---|---|---|---|---|
| settled, front | 1.010 | 0.974 | 2.0 px | 0 of 58,165 | 0.19 / 1 level (1013 px, judged) |
| settled, back | 1.007 | 0.936 | 2.0 px | 0 of 42,253 | 4.5 / 41 (cape in front; not judged) |
| turned, front | 1.087 | 0.883 | 9.6 px | 0 of 50,975 | 6.6 / 29 (cloth lags the twist; not judged) |
| turned, back | 1.005 | 0.899 | 6.4 px | 0 of 45,117 | 24 / 131 (not judged) |

The garment draws, and it sits where plain skinning puts it; the body and background (everything no garment covers
or touches) are the same picture to the level. The only region where plugin and control must agree is the waist, whose
vertices the CPU skins: there the two lit, untextured frames differ by 0.19 levels on average. Everywhere else the cloth
is meant to differ from the skin, and does by the cloth's own swing. Run it:

```sh
cargo run --release --features render --example render -- glb=skirt_cape_with_body.glb out=frames tag=on_shaded plugin=1 \
    bone=mixamorig:Spine axis=y deg=50 yaws=30,150     # then plugin=0 (the control), mask=1 and plain=1 in the same way
python3 examples/render_compare.py frames skirt_cape_with_body.glb
```

### Against the reference, over the same motion

(These numbers were measured on the spec 3.0 fixtures. Spec 4.0 changed how the garment is drawn, not the step: the
`f64` goldens replay bit for bit.)

The render once showed a few millimetres of skin through the skirt at the right hip in the turned front view, with the
plugin on and not with it off. That came from the backstop rows' blended normals and is gone (below). `examples/dump.rs` (headless, no GPU, no feature) runs the plugin over the same motion (31 frames at
rest, then the spine turned 50 degrees about Y over 120 frames, a fixed 1/60 s) and writes every frame's particles;
`examples/reference_compare.py` runs golem's float64 solver (`golem_blender.dressing.xpbd`) over the file's own arrays
(read back by `golem_mcp.cloth_export.read_cloths`) with the same skinning matrices, and compares:

| | |
|---|---|
| Particle deviation, `bevy_drape` (f32) against the reference (f64), all 596 particles | frame 120: max 3.0e-5, p99 2.2e-5; worst over the 121 frames 1.29e-4 (limit, fixed first: 5e-4) |
| Rows whose nearest triangle changed from the frame before | 2001 in the 120 frames, at most 39 in one; 48 of them to a triangle sharing no vertex with the one before |
| Skirt particles inside the body mesh at frame 120 | 0 of 392 in both, deepest 0.9 mm clear |
| Skirt render vertices / triangles inside | 0 of 3393 / 0 of 6460 in both, deepest 0.8 mm clear |
| Cape | 0 of 204 particles, 0 of 341 triangles, in both |

Each backstop row on the skin reads the nearest triangle of the skin surface, picked every solver frame (above). (Before
spec 3.0 it read the body triangle it was drafted on, so a sleeve that swung into the cape was never found.)

`tests/fixtures/traveller.glb` (top, jacket, cape; the cape reads the body, the top and the jacket) over an arm turned
about one axis, 121 frames after 30 at rest, the same two programs:

| Joint turned (RightArm, 80 degrees) | Pick switches (rows, from the frame before) | Of them to a triangle sharing no vertex | Deviation, max over all frames (limit 5e-4) |
|---|---|---|---|
| about x, -80 | 866 | 0 | 1.13e-4 |
| about x, +80 | 831 | 0 | 4.65e-5 |
| about y, -80 | 773 | 2 | 1.18e-4 |
| about y, +80 | 728 | 0 | 9.01e-5 |
| about z, -70 | 784 | 0 | 5.44e-5 |
| about z, +70 | 650 | 0 | 6.74e-5 |

The pick switches in nearly every frame (a row slides from one triangle of the body to the next) and the two programs
still agree to 1.2e-4. `examples/reference_compare.py` counts the switches with `BONE` and `AXIS` set as `dump.rs`
was given.

Units are the file's; the fixture's figure is the dressing's metres times 0.55.

`cargo test --doc` runs the doctests, which nextest does not. `tests/fixtures/README.md` says where the two GLBs came from.

## Licence

MIT OR Apache-2.0, at your option. See `LICENSE-MIT` and `LICENSE-APACHE`.
