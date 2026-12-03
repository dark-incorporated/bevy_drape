# bevy_drape

XPBD cloth for Bevy: the cape, skirt or dress of a glTF character hangs from the body and moves with it, by the same step
that the character's Python reference (`Ladvien/golem_mcp`, `golem_blender.dressing.xpbd`) runs when it judges the garment.

> ⚠️ **Vibe Coded.** Written by AI agents working from a human's direction, covered by tests rather than a line-by-line human review. Read the code before you rely on it for something you care about.

[![CI](https://github.com/dark-incorporated/bevy_drape/actions/workflows/ci.yml/badge.svg)](https://github.com/dark-incorporated/bevy_drape/actions/workflows/ci.yml)
[![licence](https://img.shields.io/badge/licence-MIT%20OR%20Apache--2.0-blue.svg)](#licence)

**Status:** new (0.1, not yet published) · no Bevy yet · MSRV 1.97.1

**Why:** a garment drafted in code is judged in Python before it ships, and has to hang the same way in the game. The
judge (the evaluator's `ClothSim`, in `float64`) and this crate are one algorithm, and the crate's tests replay the
judge's golden files to prove it. The plan is `docs/plans/cloth-simulation.md` in `Ladvien/golem_mcp`.

This release is the step only. Loading the glTF extension, posing the pins from the skeleton and writing the mesh
(a Bevy plugin) come later, and until then the crate has no dependencies at all.

## Quick start

```rust,ignore
use bevy_drape::{ClothSim, Pose, Rig, State};

let rig = Rig::new(arrays)?;              // `arrays: RigArrays<f32>`; a malformed rig is refused by name
let pose = Pose::zeros(&rig);             // the body's pins and colliders, in the cloth's model space
let mut state = State::at_rest(&rig);
let mut sim = ClothSim::new(rig);
// each 60 Hz frame, with the pose at its start and at its end:
sim.step_frame(&mut state, &pose, &pose)?;
```

`Rig::new` takes `RigArrays`, the arrays of the Python `ClothRig`: particles with their inverse masses (0 is a pin),
distance rows and Bergou bend stencils stored in colour order, one tether for every free particle, optional
max-distance and backstop rows, and capsule and sphere radii. A complete example is in the crate's docs.

## How it works

- **The step.** Eight substeps of one coloured Gauss-Seidel pass at 480 Hz: predict, distance, bend, tethers, max
  distance, backstop, capsules, spheres, velocity. [`ClothSim::step_frame`] is one 60 Hz frame; nothing allocates.
  The method is XPBD (DOI 10.1145/2994258.2994272) with small steps (10.1145/3309486.3340247), long range attachments
  (10.2312/SCA/SCA12/305-310) and Bergou's quadratic bend (10.2312/SGP/SGP06/227-230).
- **`f32` and `f64`.** The step is generic over [`Real`]. The game runs `f32`; `f64` is the reference's own precision.
- **Bit for bit.** In `f64` the step gives the Python reference's bits. That is possible because the step uses only
  `+ - * /` and `sqrt` (no `mul_add`, no trigonometry, no `exp`), writes every sum left to right, and solves the
  constraints in the order the rig stores them. The crate asks the compiler for nothing else; fast-math and
  `-C llvm-args=-fp-contract` must stay off.
- **The pose.** The step reads a `Pose`: the skinned pin targets, backstop surface and collider end points at the
  start and the end of the frame, interpolated per substep as `a + (b - a) * t`. Producing it from a skeleton is the
  pose layer, which is not in this crate yet.

## Tests

`cargo nextest run` replays three golden files from `tests/golden/` (a patch hanging from swaying pins; a patch a
capsule and a sphere push through; a patch with tethers, max distance and a backstop at work) through the step:

| Precision | Match |
|---|---|
| `f64` | every position after every frame, and the final velocities, equal bit for bit (0.0) |
| `f32` | within 5e-4 m in the first 10 frames and 1e-4 m in the last 60, and the same colliders push on every frame in both windows; the tolerances were fixed before the first run (see the top of `tests/golden.rs`) |

`tests/golden.rs` also pins each file's sha256 to the one `Ladvien/golem_mcp` wrote. `tests/rig.rs` checks that a rig
that would index out of bounds or disagree with the reference is refused, with the reference's rule names.
`cargo test --doc` runs the doctests, which nextest does not. `cargo bench --bench step` prints milliseconds per
60 Hz frame for 196 to 3600 particles with every constraint type.

## Licence

MIT OR Apache-2.0, at your option. See `LICENSE-MIT` and `LICENSE-APACHE`.
