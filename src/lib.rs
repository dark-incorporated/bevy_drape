//! `bevy_drape`: XPBD cloth for the capes, skirts and dresses of a glTF character.
//!
//! `ClothPlugin` is the runtime (feature `bevy`, on by default): it reads the `DARKINC_xpbd_cloth` extension of a dressed GLB (see `export`),
//! poses the cloth from the spawned skeleton, steps it and drives the garment's bones from it, so that Bevy's skinning
//! draws the garment where the cloth is; the README has the contract.
//! [`GolemAttributes`] registers the vertex attributes golem writes beside glTF's own on Bevy's `GltfPlugin`.
//!
//! Under it, the step is plain functions with no `App` in sight: build a [`Rig`] from its arrays, compile it into a
//! [`ClothSim`], and give [`ClothSim::step_frame`] a [`State`] and the [`Pose`] the body has at the start and the
//! end of the frame. It is generic over `f32` (the game) and `f64` (the reference): [`Real`].
//!
//! [`Kernel`] steps the cloths of a character together over poses the caller makes, in either precision, with no
//! engine: `default-features = false` is the step, the kernel and the surface pick.
//!
//! It is the step of `golem_blender.dressing.xpbd`, the Python reference that judges a garment, written again
//! operation for operation. `tests/golden.rs` replays that reference's golden files: in `f64` bit for bit, in
//! `f32` within a tolerance written in the test.
//!
//! ```
//! use bevy_drape::{ClothSim, Pose, Rig, RigArrays, State};
//!
//! // Two particles joined by a spring-like distance row: one pinned, one free, hanging on its tether.
//! let rig = Rig::new(RigArrays {
//!     name: "pendulum".into(),
//!     damping_per_s: 2.0_f64,
//!     gravity_mps2: [0.0, 0.0, -9.81],
//!     rest: vec![[0.0, 0.0, 0.0], [0.0, 0.0, -0.1]],
//!     inverse_mass: vec![0.0, 100.0],
//!     distance_pairs: vec![[0, 1]],
//!     distance_rest_m: vec![0.1],
//!     distance_compliance: vec![1e-6],
//!     distance_colour_ends: vec![1],
//!     bend_ids: vec![],
//!     bend_k: vec![],
//!     bend_rest_m: vec![],
//!     bend_compliance: vec![],
//!     bend_colour_ends: vec![],
//!     tether_particle: vec![1],
//!     tether_anchor: vec![0],
//!     tether_length_m: vec![0.102],
//!     max_distance_particle: vec![],
//!     max_distance_m: vec![],
//!     backstop_particle: vec![],
//!     backstop_offset_m: vec![],
//!     ceiling_particle: vec![],
//!     ceiling_standoff_m: vec![],
//!     capsule_radius_a_m: vec![],
//!     capsule_radius_b_m: vec![],
//!     sphere_radius_m: vec![],
//! })?;
//! let mut pose = Pose::zeros(&rig);
//! pose.target = rig.arrays().rest.clone();
//! let mut state = State::at_rest(&rig);
//! let mut sim = ClothSim::new(rig);
//! for _ in 0..60 {
//!     sim.step_frame(&mut state, &pose, &pose)?;
//! }
//! assert!((state.x[1][2] + 0.1).abs() < 1e-3); // it hangs where it was
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]

pub mod bones;
#[cfg(feature = "bevy")]
pub mod export;
#[cfg(feature = "bevy")]
mod gltf;
#[cfg(feature = "bevy")]
mod golem;
#[cfg(feature = "bevy")]
pub mod helpers;
pub mod kernel;
mod pose;
mod real;
mod rig;
#[cfg(feature = "bevy")]
mod runtime;
#[cfg(feature = "bevy")]
pub mod skin;
#[cfg(feature = "bevy")]
pub mod stack;
mod step;
pub mod surface;

pub use bones::GarmentBones;
#[cfg(feature = "bevy")]
pub use gltf::{ClothFault, ClothFaults, ClothGltfHandler};
#[cfg(feature = "bevy")]
pub use golem::{ATTRIBUTE_GOLEM_HM08, GolemAttributes};
#[cfg(feature = "bevy")]
pub use helpers::{
    HelperBone, HelperBonesPlugin, HelperCharacter, HelperError, HelperFile, HelperNode, HelperRejected,
    HelperRule, HelperRuntime, HelperSystems, helper_global,
};
pub use kernel::{Kernel, KernelError};
pub use pose::{Pose, PoseError, triangle_plane};
pub use real::Real;
pub use rig::{Rig, RigArrays, RigError, RigRule};
#[cfg(feature = "bevy")]
pub use runtime::{
    ClothCharacter, ClothNode, ClothPlugin, ClothRejected, ClothRuntime, ClothSettings, ClothSystems,
    ClothTimestep, MAX_CATCH_UP_SUBSTEPS,
};
#[cfg(feature = "bevy")]
pub use stack::{ClothError, ClothStack, Layer};
pub use step::{ClothSim, FrameReport, State, StepError};

/// Frames a second the reference runs at.
pub const FRAME_RATE_HZ: u32 = 60;
/// Substeps in a frame. Chosen: Small Steps (DOI 10.1145/3309486.3340247) prefers substeps to iterations; set
/// after measuring.
pub const SUBSTEPS_PER_FRAME: usize = 8;
/// The length of a substep in seconds, `1 / 480`, the one `f64` division every port starts from.
pub const SUBSTEP_S: f64 = 1.0 / 480.0;
