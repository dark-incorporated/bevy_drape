# Changelog

All notable changes to this crate are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **The XPBD cloth step as plain functions, generic over `f32` and `f64`.** `Rig::new(RigArrays)` validates a cloth once and refuses by the reference's rule names (`wrong_shape`, `colour_shares_particle`, `missing_tether`, ...); `ClothSim::new(rig)` compiles it; `ClothSim::step_frame(&mut State, &Pose, &Pose)` runs one 60 Hz frame of eight substeps (predict, distance, Bergou bend with the rest residual, tethers, max distance, backstop, capsules, spheres, velocity) and allocates nothing. `FrameReport` counts what each collider and limit did. There is no `App` and no dependency.
- **`tests/golden.rs`:** the three golden files written by `Ladvien/golem_mcp`'s `scripts/write_cloth_golden.py` (`dc2b703`), replayed in `f64` bit for bit and in `f32` within tolerances fixed before the first run, plus a test that pins each copy's sha256 to the reference's.
- **`tests/rig.rs`:** one case for each of the 23 rules a rig can break.
- **`benches/step.rs`:** milliseconds per 60 Hz frame from 196 to 3600 particles with every constraint type, `f32` and `f64`.
