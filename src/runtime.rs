//! The runtime: components, the plugin and the systems that run the cloth of a spawned glTF scene.
//!
//! Each frame, after animation and before transform propagation, three systems run in order:
//!
//! 1. [`ClothSystems::Build`] builds a [`ClothRuntime`] for each new scene with a [`ClothCharacter`]: it takes the
//!    skin and the render mesh of every garment, gives the instance its own copy of the mesh, and takes the
//!    [`SkinnedMesh`] off it (the cloth, and the CPU for what the cloth does not place, skin it from here on);
//! 2. [`ClothSystems::Step`] reads the world matrices of the skeleton and of the garments from the *local*
//!    [`Transform`]s of their ancestors (the [`GlobalTransform`](bevy::transform::components::GlobalTransform) is
//!    still last frame's), makes the skinning matrices, and steps the stack by a whole number of 1/480 s substeps;
//! 3. [`ClothSystems::Write`] writes the garments' positions, normals and tangents into their meshes.
//!
//! The cloth is simulated in world space, in the file's length unit, with the file's gravity as a world vector: a
//! character that is moved through the world drags its cloth behind it. A character whose skinning matrices carry a
//! scale (a scaled scene root, a scaled joint) is not stepped, and says so once: the step's rest lengths are the
//! file's.

use crate::SUBSTEP_S;
use crate::export::SCALE_TOL;
use crate::garment::Garment;
use crate::gltf::{ClothFaults, ClothGltfHandler};
use crate::skin::Skinning;
use crate::stack::ClothStack;
use bevy::app::{AnimationSystems, App, Plugin, PostUpdate};
use bevy::asset::{Assets, Handle};
use bevy::camera::visibility::{DynamicSkinnedMeshBounds, NoFrustumCulling};
use bevy::ecs::component::Component;
use bevy::ecs::entity::Entity;
use bevy::ecs::hierarchy::{ChildOf, Children};
use bevy::ecs::prelude::{Commands, IntoScheduleConfigs, Query, Res, ResMut, SystemSet, With, Without};
use bevy::ecs::reflect::ReflectComponent;
use bevy::ecs::resource::Resource;
use bevy::gltf::extensions::GltfExtensionHandlers;
use bevy::log::{error, warn_once};
use bevy::math::Mat4;
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::mesh::{Mesh, Mesh3d};
use bevy::reflect::Reflect;
use bevy::time::Time;
use bevy::transform::TransformSystems;
use bevy::transform::components::Transform;
use std::collections::HashMap;
use std::sync::Arc;

/// The most substeps one frame runs. Chosen: four frames at 60 Hz. A frame that owes more (a hitch, a load) drops
/// the rest of what it owes instead of racing to catch up, which would make the next frame hitch too.
pub const MAX_CATCH_UP_SUBSTEPS: usize = 32;

/// A frame's owed time is this many substeps more generous than it is, so that a `Fixed(1/60)` frame computed in
/// `f32` is 8 substeps and not 7.99999. Chosen: a thousandth of a substep, far below anything a frame time resolves.
const SLACK_SUBSTEPS: f64 = 1.0e-3;

/// The whole substeps `owed_s` seconds buy, at most [`MAX_CATCH_UP_SUBSTEPS`], and the seconds left over. A frame
/// that owes more than the cap drops the rest.
fn owed_substeps(owed_s: f64) -> (usize, f64) {
    let owed = ((owed_s / SUBSTEP_S) + SLACK_SUBSTEPS).floor().max(0.0) as usize;
    let count = owed.min(MAX_CATCH_UP_SUBSTEPS);
    let left = if owed > count { 0.0 } else { (owed_s - count as f64 * SUBSTEP_S).max(0.0) };
    (count, left)
}

/// On a garment node's entity: the cloth's position in the file's list.
#[derive(Component, Reflect, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[reflect(Component)]
pub struct ClothNode(pub usize);

/// On a glTF scene's root entity: the file's cloths, compiled, as the loader read them. The data is shared between
/// every spawn of the scene.
#[derive(Component, Reflect, Clone, Debug)]
#[reflect(opaque, Component, Clone, Debug)]
pub struct ClothCharacter(pub Arc<ClothStack>);

/// On a scene root with a [`ClothCharacter`]: the instance's simulation, built the first frame its nodes are in the
/// world.
#[derive(Component)]
pub struct ClothRuntime {
    stack: ClothStack,
    joints: Vec<usize>,
    garments: Vec<Garment>,
    inverse_binds: Vec<Vec<Mat4>>,
    chain: Chain,
    skin: Vec<Vec<Skinning>>,
    local_from_world: Vec<Mat4>,
    accumulator_s: f64,
    substeps: u64,
    suspended: Option<String>,
    failed: Option<String>,
}

impl ClothRuntime {
    /// The cloths and their state.
    pub fn stack(&self) -> &ClothStack {
        &self.stack
    }

    /// The mesh handle each garment is written into: this instance's own copy, one per cloth.
    pub fn meshes(&self) -> impl Iterator<Item = &Handle<Mesh>> {
        self.garments.iter().map(|g| &g.handle)
    }

    /// How many substeps the instance has run.
    pub fn substeps(&self) -> u64 {
        self.substeps
    }

    /// Why the instance stopped for good (a collapsed backstop triangle, a skinning matrix that is not finite),
    /// if it did.
    pub fn failure(&self) -> Option<&str> {
        self.failed.as_deref()
    }
}

/// On a scene root whose cloth could not be built, so that it is not tried every frame.
#[derive(Component, Debug, Clone, PartialEq, Eq)]
pub struct ClothRejected(pub String);

/// How long each step is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClothTimestep {
    /// The frame's own delta time, in whole 1/480 s substeps with the remainder carried to the next frame.
    Delta,
    /// This many seconds every frame, whatever the frame took: a replay of a recorded clip is exact.
    Fixed(f32),
}

/// The plugin's settings, as a resource.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct ClothSettings {
    /// How long each step is.
    pub timestep: ClothTimestep,
}

/// The systems of this crate, for ordering against your own.
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ClothSystems {
    /// Builds a [`ClothRuntime`] for each new scene with a [`ClothCharacter`].
    Build,
    /// Steps the cloths.
    Step,
    /// Writes the garments' meshes.
    Write,
}

/// Cloth for glTF scenes: registers the glTF hook and the systems. A `Fixed` timestep that is not a positive,
/// finite number of seconds is refused with an `error!` and the plugin installs nothing.
///
/// Add it after [`GltfPlugin`](bevy::gltf::GltfPlugin), or before: the handler list is created by whichever comes
/// first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothPlugin {
    /// How long each step is.
    pub timestep: ClothTimestep,
}

impl Default for ClothPlugin {
    fn default() -> Self {
        Self { timestep: ClothTimestep::Delta }
    }
}

impl Plugin for ClothPlugin {
    fn build(&self, app: &mut App) {
        if let ClothTimestep::Fixed(dt) = self.timestep
            && !(dt.is_finite() && dt > 0.0)
        {
            error!(
                "ClothPlugin timestep Fixed({dt}) is refused: it must be a positive, finite number of seconds; \
                 the plugin is not installed"
            );
            return;
        }
        app.init_resource::<GltfExtensionHandlers>().init_resource::<ClothFaults>();
        let faults = app.world().resource::<ClothFaults>().clone();
        #[cfg(target_family = "wasm")]
        bevy::tasks::block_on(async {
            app.world_mut()
                .resource_mut::<GltfExtensionHandlers>()
                .0
                .write()
                .await
                .push(Box::new(ClothGltfHandler::new(faults)))
        });
        #[cfg(not(target_family = "wasm"))]
        app.world_mut()
            .resource_mut::<GltfExtensionHandlers>()
            .0
            .write_blocking()
            .push(Box::new(ClothGltfHandler::new(faults)));
        app.register_type::<ClothNode>()
            .register_type::<ClothCharacter>()
            .insert_resource(ClothSettings { timestep: self.timestep })
            .configure_sets(
                PostUpdate,
                (ClothSystems::Build, ClothSystems::Step, ClothSystems::Write)
                    .chain()
                    .after(AnimationSystems)
                    .before(TransformSystems::Propagate),
            )
            .add_systems(
                PostUpdate,
                (
                    build_runtimes.in_set(ClothSystems::Build),
                    step_runtimes.in_set(ClothSystems::Step),
                    write_meshes.in_set(ClothSystems::Write),
                ),
            );
    }
}

/// The entities whose local transforms make the skeleton's and the garments' world matrices: every ancestor of a
/// target, parents before children.
#[derive(Debug, Default)]
struct Chain {
    entities: Vec<Entity>,
    parent: Vec<Option<usize>>,
    world: Vec<Mat4>,
    /// Per cloth, the chain index of each joint of its skin.
    joints: Vec<Vec<usize>>,
    /// Per cloth, the chain index of its mesh entity.
    garment: Vec<usize>,
}

impl Chain {
    fn build(targets: &[(Vec<Entity>, Entity)], parents: &Query<&ChildOf>) -> Self {
        let mut chain = Self::default();
        let mut index: HashMap<Entity, usize> = HashMap::new();
        let mut at = |entity: Entity, chain: &mut Self| -> usize {
            if let Some(&i) = index.get(&entity) {
                return i;
            }
            let mut path = vec![entity];
            while let Ok(child_of) = parents.get(*path.last().unwrap_or(&entity)) {
                path.push(child_of.parent());
            }
            let mut above = None;
            for e in path.into_iter().rev() {
                let i = *index.entry(e).or_insert_with(|| {
                    chain.entities.push(e);
                    chain.parent.push(above);
                    chain.entities.len() - 1
                });
                above = Some(i);
            }
            above.unwrap_or(0)
        };
        for (joints, garment) in targets {
            let slots = joints.iter().map(|&j| at(j, &mut chain)).collect();
            chain.joints.push(slots);
            let g = at(*garment, &mut chain);
            chain.garment.push(g);
        }
        chain.world = vec![Mat4::IDENTITY; chain.entities.len()];
        chain
    }

    /// The world matrices from the local transforms, or the entity that has none.
    fn refresh(&mut self, transforms: &Query<&Transform>) -> Result<(), Entity> {
        for i in 0..self.entities.len() {
            let local = transforms.get(self.entities[i]).map_err(|_| self.entities[i])?.to_matrix();
            self.world[i] = match self.parent[i] {
                Some(p) => self.world[p] * local,
                None => local,
            };
        }
        Ok(())
    }
}

fn rows(m: Mat4) -> Skinning {
    [
        [m.x_axis.x, m.y_axis.x, m.z_axis.x, m.w_axis.x],
        [m.x_axis.y, m.y_axis.y, m.z_axis.y, m.w_axis.y],
        [m.x_axis.z, m.y_axis.z, m.z_axis.z, m.w_axis.z],
    ]
}

impl ClothRuntime {
    /// The skinning matrices and garment inverses of the current local transforms; `Err` says why they cannot be
    /// used (no transform, a scale, a NaN).
    fn refresh(&mut self, transforms: &Query<&Transform>) -> Result<(), String> {
        self.chain.refresh(transforms).map_err(|e| format!("{e} has no Transform"))?;
        for (i, slots) in self.chain.joints.iter().enumerate() {
            for (k, &slot) in slots.iter().enumerate() {
                let m = self.chain.world[slot] * self.inverse_binds[i][k];
                if !m.is_finite() {
                    return Err(format!("the skinning matrix of joint {k} of cloth {i} is not finite"));
                }
                let scale = [
                    m.x_axis.truncate().length(),
                    m.y_axis.truncate().length(),
                    m.z_axis.truncate().length(),
                ];
                if scale.iter().any(|s| (s - 1.0).abs() > SCALE_TOL) {
                    return Err(format!(
                        "the skinning matrix of joint {k} of cloth {:?} has column lengths {scale:?}: the cloth is simulated in the \
                         file's units, so a scaled character does not step",
                        self.stack.layers()[i].cloth.name
                    ));
                }
                self.skin[i][k] = rows(m);
            }
            let world = self.chain.world[self.chain.garment[i]];
            if !world.is_finite() || world.determinant() == 0.0 {
                return Err(format!("the garment of cloth {i} has a world matrix that cannot be inverted"));
            }
            self.local_from_world[i] = world.inverse();
        }
        Ok(())
    }

    fn write(&mut self, meshes: &mut Assets<Mesh>) -> Result<(), String> {
        for (i, garment) in self.garments.iter_mut().enumerate() {
            let Some(mut mesh) = meshes.get_mut(&garment.handle) else {
                return Err(format!("the mesh of cloth {i} is gone from Assets<Mesh>"));
            };
            garment.write(&mut mesh, &self.stack.layers()[i], &self.skin[i], self.local_from_world[i])?;
        }
        Ok(())
    }
}

/// A scene root whose cloth has not been built, and has not been refused.
type Unbuilt = (Without<ClothRuntime>, Without<ClothRejected>);

#[allow(clippy::too_many_arguments)]
fn build_runtimes(
    mut commands: Commands,
    roots: Query<(Entity, &ClothCharacter), Unbuilt>,
    children: Query<&Children>,
    parents: Query<&ChildOf>,
    markers: Query<&ClothNode>,
    skinned: Query<(Entity, &Mesh3d, &SkinnedMesh)>,
    transforms: Query<&Transform>,
    bindposes: Res<Assets<SkinnedMeshInverseBindposes>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    for (root, character) in &roots {
        let built = build_one(
            root,
            character,
            &children,
            &parents,
            &markers,
            &skinned,
            &transforms,
            &bindposes,
            &mut meshes,
        );
        match built {
            Ok((runtime, stripped)) => {
                for (entity, handle) in stripped {
                    commands
                        .entity(entity)
                        .remove::<(SkinnedMesh, DynamicSkinnedMeshBounds)>()
                        .insert((NoFrustumCulling, Mesh3d(handle)));
                }
                commands.entity(root).insert(runtime);
            }
            Err(refusal) => {
                error!("cloth on {root}: {refusal}");
                commands.entity(root).insert(ClothRejected(refusal));
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build_one(
    root: Entity,
    character: &ClothCharacter,
    children: &Query<&Children>,
    parents: &Query<&ChildOf>,
    markers: &Query<&ClothNode>,
    skinned: &Query<(Entity, &Mesh3d, &SkinnedMesh)>,
    transforms: &Query<&Transform>,
    bindposes: &Assets<SkinnedMeshInverseBindposes>,
    meshes: &mut Assets<Mesh>,
) -> Result<(ClothRuntime, Vec<(Entity, Handle<Mesh>)>), String> {
    let stack = (*character.0).clone();
    let count = stack.layers().len();
    let mut nodes: Vec<Option<Entity>> = vec![None; count];
    for entity in children.iter_descendants(root) {
        if let Ok(ClothNode(cloth)) = markers.get(entity) {
            nodes[*cloth] = Some(entity);
        }
    }
    let mut targets = Vec::with_capacity(count);
    let mut inverse_binds = Vec::with_capacity(count);
    let mut garments = Vec::with_capacity(count);
    let mut stripped = Vec::with_capacity(count);
    let mut joints = Vec::with_capacity(count);
    for (i, layer) in stack.layers().iter().enumerate() {
        let name = &layer.cloth.name;
        let node =
            nodes[i].ok_or_else(|| format!("cloth {name:?}: its node has no entity under the scene root"))?;
        let (mesh_entity, mesh3d, skin) =
            children
                .iter_descendants(node)
                .find_map(|e| skinned.get(e).ok())
                .ok_or_else(|| format!("cloth {name:?}: no skinned mesh under its node"))?;
        let ibm = bindposes
            .get(&skin.inverse_bindposes)
            .ok_or_else(|| format!("cloth {name:?}: its inverse bind matrices are not loaded"))?;
        if ibm.len() != skin.joints.len() {
            return Err(format!(
                "cloth {name:?}: {} inverse bind matrices for {} joints",
                ibm.len(),
                skin.joints.len()
            ));
        }
        let Some(source) = meshes.get(&mesh3d.0) else {
            return Err(format!(
                "cloth {name:?}: the garment's mesh is not in Assets<Mesh> (load it with RenderAssetUsages::MAIN_WORLD)"
            ));
        };
        let mut copy = source.clone();
        Garment::strip_skin(&mut copy);
        let handle = meshes.add(copy);
        let source =
            meshes.get(&mesh3d.0).ok_or_else(|| format!("cloth {name:?}: the garment's mesh vanished"))?;
        let garment = Garment::from_mesh(source, handle.clone(), layer.cloth.binding.particle.len())
            .map_err(|e| format!("cloth {name:?}: {e}"))?;
        garments.push(garment);
        stripped.push((mesh_entity, handle));
        joints.push(skin.joints.len());
        inverse_binds.push(ibm.to_vec());
        targets.push((skin.joints.clone(), mesh_entity));
    }
    let chain = Chain::build(&targets, parents);
    let skin = joints.iter().map(|&j| vec![[[0.0; 4]; 3]; j]).collect();
    let mut runtime = ClothRuntime {
        stack,
        joints,
        garments,
        inverse_binds,
        chain,
        skin,
        local_from_world: vec![Mat4::IDENTITY; count],
        accumulator_s: 0.0,
        substeps: 0,
        suspended: None,
        failed: None,
    };
    runtime.refresh(transforms)?;
    let mats: Vec<&[Skinning]> = runtime.skin.iter().map(Vec::as_slice).collect();
    runtime.stack.place(&mats, &runtime.joints).map_err(|e| e.to_string())?;
    runtime.write(meshes)?;
    Ok((runtime, stripped))
}

fn step_runtimes(
    time: Res<Time>,
    settings: Res<ClothSettings>,
    mut runtimes: Query<(Entity, &mut ClothRuntime)>,
    transforms: Query<&Transform>,
) {
    let dt = match settings.timestep {
        ClothTimestep::Delta => time.delta_secs(),
        ClothTimestep::Fixed(dt) => dt,
    };
    for (root, mut runtime) in &mut runtimes {
        let runtime = &mut *runtime;
        if runtime.failed.is_some() {
            continue;
        }
        runtime.suspended = None;
        if let Err(reason) = runtime.refresh(&transforms) {
            warn_once!("cloth on {root} does not step: {reason}");
            runtime.suspended = Some(reason);
            continue;
        }
        let (count, left) = owed_substeps(runtime.accumulator_s + f64::from(dt));
        runtime.accumulator_s = left;
        if count == 0 {
            continue;
        }
        let mats: Vec<&[Skinning]> = runtime.skin.iter().map(Vec::as_slice).collect();
        match runtime.stack.step(&mats, &runtime.joints, count) {
            Ok(()) => runtime.substeps += count as u64,
            Err(e) => {
                error!("cloth on {root} stops: {e}");
                runtime.failed = Some(e.to_string());
            }
        }
    }
}

fn write_meshes(
    mut runtimes: Query<(Entity, &mut ClothRuntime), With<ClothCharacter>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    for (root, mut runtime) in &mut runtimes {
        if runtime.failed.is_some() || runtime.suspended.is_some() {
            continue;
        }
        if let Err(e) = runtime.write(&mut meshes) {
            error!("cloth on {root} stops: {e}");
            runtime.failed = Some(e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sixtieth_of_a_second_is_eight_substeps_whatever_the_float_says() {
        assert_eq!(owed_substeps(f64::from(1.0_f32 / 60.0)).0, 8);
        assert_eq!(owed_substeps(f64::from(1.0_f32 / 30.0)).0, 16);
    }

    #[test]
    fn the_remainder_is_carried_and_a_long_hitch_is_dropped() {
        let (count, left) = owed_substeps(0.003);
        assert_eq!(count, 1);
        assert!((left - (0.003 - SUBSTEP_S)).abs() < 1e-12);
        // The carried 0.9 ms and another 3.5 ms owe 4.4 ms: two substeps and 0.2 ms over.
        let (count, left) = owed_substeps(left + 0.0035);
        assert_eq!(count, 2);
        assert!(left > 0.0 && left < SUBSTEP_S);
        assert_eq!(owed_substeps(0.0), (0, 0.0));
        assert_eq!(owed_substeps(0.5), (MAX_CATCH_UP_SUBSTEPS, 0.0));
    }
}
