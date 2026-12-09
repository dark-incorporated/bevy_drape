//! The helper bones of `DARKINC_helper_bones` 1.0 (golem_mcp #280): the nodes that carry a plate's lames.
//!
//! A helper bone is a node that is a child of a body's Arm joint and a joint of a garment's skin. Its motion is a
//! fixed blend of two driver joints, the Shoulder and the Arm, stated by the file; the game computes it every frame,
//! after the animation and before the skin is drawn. The formula is the README's (golem_mcp, "The
//! `DARKINC_helper_bones` extension") and [`helper_global`] is it in `f32`; `tests/helpers.rs` replays the golden file
//! that `golem_blender.dressing.helpers.helper_globals`, the reference, wrote.
//!
//! [`HelperBonesPlugin`] runs whenever a file holds the extension, with or without a cloth in it; [`ClothPlugin`](crate::ClothPlugin)
//! adds it, so a game that already has the one has the other. Three systems run in order, after
//! animation and before the cloth (which reads the skeleton's local transforms) and transform propagation:
//!
//! 1. [`HelperSystems::Build`] builds a [`HelperRuntime`] for each scene with a [`HelperCharacter`];
//! 2. [`HelperSystems::Refresh`] reads the skeleton's world matrices from the local [`Transform`]s of the ancestors
//!    (the `GlobalTransform` is still last frame's);
//! 3. [`HelperSystems::Drive`] sets every helper's local [`Transform`].

use crate::gltf::{ClothFault, ClothFaults};
use crate::runtime::{Chain, ClothSystems};
use bevy::app::{AnimationSystems, App, Plugin, PostUpdate};
use bevy::asset::{Assets, LoadContext};
use bevy::ecs::component::Component;
use bevy::ecs::entity::Entity;
use bevy::ecs::hierarchy::{ChildOf, Children};
use bevy::ecs::prelude::{Commands, IntoScheduleConfigs, Query, Res, SystemSet, Without};
use bevy::ecs::reflect::ReflectComponent;
use bevy::ecs::world::{EntityWorldMut, World};
use bevy::gltf::extensions::{ErasedGltfExtensionHandler, GltfExtensionHandler, GltfExtensionHandlers};
use bevy::gltf::gltf::json::Value;
use bevy::gltf::{GltfLoaderSettings, gltf};
use bevy::log::{error, warn_once};
use bevy::math::{Mat3, Mat4, Quat, Vec3, Vec4};
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::reflect::Reflect;
use bevy::transform::TransformSystems;
use bevy::transform::components::Transform;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The extension's name.
pub const EXTENSION: &str = "DARKINC_helper_bones";
/// The extension's version this reads.
pub const SPEC_VERSION: &str = "1.0";

/// A rule a file's helper bones can break.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelperRule {
    /// The extension is in `extensionsRequired`: it is only ever used.
    ExtensionRequiredNotUsed,
    /// `specVersion` is not [`SPEC_VERSION`].
    UnknownSpecVersion,
    /// A field is missing or is not what the specification says.
    Malformed,
    /// A node or skin index the file does not have.
    OutOfRange,
    /// A blend outside [0, 1], or a pivot that is not finite.
    BadNumber,
    /// The two drivers are one node, or the helper is one of them.
    Drivers,
    /// Two helpers are one node.
    DuplicateNode,
}

impl HelperRule {
    /// The rule's name, as the logs and [`ClothFaults`] carry it.
    pub fn name(self) -> &'static str {
        match self {
            Self::ExtensionRequiredNotUsed => "helper_extension_required_not_used",
            Self::UnknownSpecVersion => "helper_unknown_spec_version",
            Self::Malformed => "helper_malformed",
            Self::OutOfRange => "helper_out_of_range",
            Self::BadNumber => "helper_bad_number",
            Self::Drivers => "helper_drivers",
            Self::DuplicateNode => "helper_duplicate_node",
        }
    }
}

/// A file the reader refused: the rule, the helper (or `"file"`) and what was wrong, with the field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HelperError {
    /// The helper's name, or `"file"`.
    pub helper: String,
    /// The rule broken.
    pub rule: HelperRule,
    /// What was wrong.
    pub detail: String,
}

impl core::fmt::Display for HelperError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "helper {:?}: {}: {}", self.helper, self.rule.name(), self.detail)
    }
}

impl std::error::Error for HelperError {}

/// One helper as the file states it.
#[derive(Debug, Clone, PartialEq)]
pub struct HelperBone {
    /// The node's name.
    pub name: String,
    /// The helper's glTF node.
    pub node: usize,
    /// The skin the helper is a joint of.
    pub skin: usize,
    /// The glTF nodes of the two drivers: the Shoulder, then the Arm. The helper's node is a child of the second.
    pub drivers: [usize; 2],
    /// The share of the second driver, in [0, 1].
    pub blend: f32,
    /// The point the helper turns about, in the skinned mesh's bind space.
    pub pivot: Vec3,
}

/// The helper bones of a file.
#[derive(Debug, Clone, PartialEq)]
pub struct HelperFile {
    /// Every helper, in the file's order.
    pub helpers: Vec<HelperBone>,
}

fn refuse(helper: &str, rule: HelperRule, detail: String) -> HelperError {
    HelperError { helper: helper.to_owned(), rule, detail }
}

/// Reads the extension's body, in a document of `nodes` nodes and `skins` skins.
pub fn read_value(body: &Value, nodes: usize, skins: usize) -> Result<HelperFile, HelperError> {
    let version = body.get("specVersion").and_then(|v| v.as_str());
    if version != Some(SPEC_VERSION) {
        return Err(refuse(
            "file",
            HelperRule::UnknownSpecVersion,
            format!("specVersion {version:?}, this reads {SPEC_VERSION:?}"),
        ));
    }
    let listed = body.get("helpers").and_then(|v| v.as_array()).ok_or_else(|| {
        refuse("file", HelperRule::Malformed, "helpers is missing or not a list".to_owned())
    })?;
    let mut helpers: Vec<HelperBone> = Vec::with_capacity(listed.len());
    for (k, item) in listed.iter().enumerate() {
        let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("").to_owned();
        let who = if name.is_empty() { format!("#{k}") } else { name.clone() };
        let malformed = |field: &str| {
            refuse(&who, HelperRule::Malformed, format!("helpers[{k}].{field} is missing or the wrong type"))
        };
        let index = |value: Option<&Value>, field: &str| -> Result<usize, HelperError> {
            value.and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| malformed(field))
        };
        let node = index(item.get("node"), "node")?;
        let skin = index(item.get("skin"), "skin")?;
        let driver_list = item
            .get("drivers")
            .and_then(|v| v.as_array())
            .filter(|d| d.len() == 2)
            .ok_or_else(|| malformed("drivers"))?;
        let drivers = [index(driver_list.first(), "drivers[0]")?, index(driver_list.get(1), "drivers[1]")?];
        let blend = item.get("blend").and_then(|v| v.as_f64()).ok_or_else(|| malformed("blend"))?;
        let pivot_list = item
            .get("pivot")
            .and_then(|v| v.as_array())
            .filter(|p| p.len() == 3)
            .ok_or_else(|| malformed("pivot"))?;
        let mut pivot = [0.0_f64; 3];
        for (slot, value) in pivot.iter_mut().zip(pivot_list) {
            *slot = value.as_f64().ok_or_else(|| malformed("pivot"))?;
        }
        for (field, value, limit) in [
            ("node", node, nodes),
            ("drivers[0]", drivers[0], nodes),
            ("drivers[1]", drivers[1], nodes),
            ("skin", skin, skins),
        ] {
            if value >= limit {
                return Err(refuse(
                    &who,
                    HelperRule::OutOfRange,
                    format!("helpers[{k}].{field} is {value}, the file has {limit}"),
                ));
            }
        }
        if !(0.0..=1.0).contains(&blend) || !pivot.iter().all(|v| v.is_finite()) {
            return Err(refuse(
                &who,
                HelperRule::BadNumber,
                format!("helpers[{k}]: blend {blend} must be in [0, 1] and pivot {pivot:?} finite"),
            ));
        }
        if drivers[0] == drivers[1] || drivers.contains(&node) {
            return Err(refuse(
                &who,
                HelperRule::Drivers,
                format!("helpers[{k}]: node {node} and drivers {drivers:?} must be three nodes"),
            ));
        }
        if helpers.iter().any(|h| h.node == node) {
            return Err(refuse(
                &who,
                HelperRule::DuplicateNode,
                format!("helpers[{k}].node {node} is another helper's"),
            ));
        }
        helpers.push(HelperBone {
            name,
            node,
            skin,
            drivers,
            blend: blend as f32,
            pivot: Vec3::new(pivot[0] as f32, pivot[1] as f32, pivot[2] as f32),
        });
    }
    Ok(HelperFile { helpers })
}

/// The rotation of a matrix: its upper 3x3 with each column divided by its length (the scale taken out), as a unit
/// quaternion.
fn rotation(m: Mat4) -> Quat {
    let column = |c: Vec4| c.truncate().normalize();
    Quat::from_mat3(&Mat3::from_cols(column(m.x_axis), column(m.y_axis), column(m.z_axis))).normalize()
}

/// `amount` of the way from `start` to `end`, the short way: `end` is negated when the dot product is negative, and
/// two rotations within one `f32` epsilon of each other are blended linearly and renormalised (a `sin` of nearly
/// nothing is not divided by).
pub fn slerp_short(start: Quat, end: Quat, amount: f32) -> Quat {
    let mut end = end;
    let mut dot = start.dot(end);
    if dot < 0.0 {
        end = -end;
        dot = -dot;
    }
    if dot > 1.0 - f32::EPSILON {
        return (start + (end - start) * amount).normalize();
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    ((start * ((1.0 - amount) * theta).sin() + end * (amount * theta).sin()) / theta.sin()).normalize()
}

/// A helper's global matrix `[R | c]` in the skinned mesh's space (README, "The `DARKINC_helper_bones` extension"):
/// `ga` and `gb` the globals of its two drivers relative to the mesh node, `iba` and `ibb` their inverse bind matrices.
pub fn helper_global(ga: Mat4, iba: Mat4, gb: Mat4, ibb: Mat4, blend: f32, pivot: Vec3) -> Mat4 {
    let turn = slerp_short(rotation(ga) * rotation(iba), rotation(gb) * rotation(ibb), blend);
    let carried =
        (ga * iba).transform_point3(pivot) * (1.0 - blend) + (gb * ibb).transform_point3(pivot) * blend;
    Mat4::from_rotation_translation(turn, carried)
}

/// On the entity of a node a helper uses (a helper or one of its drivers): the node's glTF index.
#[derive(Component, Reflect, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[reflect(Component)]
pub struct HelperNode(pub usize);

/// On a glTF scene's root entity: the file's helper bones, as the loader read them.
#[derive(Component, Reflect, Clone, Debug)]
#[reflect(opaque, Component, Clone, Debug)]
pub struct HelperCharacter(pub Arc<HelperFile>);

/// On a scene root whose helpers could not be built, so that it is not tried every frame.
#[derive(Component, Debug, Clone, PartialEq, Eq)]
pub struct HelperRejected(pub String);

/// The glTF hook of the helper bones. [`HelperBonesPlugin`] registers it.
#[derive(Clone, Default)]
pub struct HelperGltfHandler {
    faults: ClothFaults,
    loaded: Option<Arc<HelperFile>>,
    /// The glTF nodes the helpers name: each helper and its drivers.
    wanted: HashSet<usize>,
    seen: HashSet<usize>,
}

impl HelperGltfHandler {
    /// A handler that records its refusals in `faults`.
    pub fn new(faults: ClothFaults) -> Self {
        Self { faults, ..Self::default() }
    }

    fn fault(&self, path: &str, helper: &str, rule: &str, detail: &str) {
        error!("{path}: {EXTENSION} is ignored: {rule}: {detail}");
        self.faults.push(ClothFault {
            path: path.to_owned(),
            cloth: helper.to_owned(),
            rule: rule.to_owned(),
            detail: detail.to_owned(),
        });
    }
}

impl GltfExtensionHandler for HelperGltfHandler {
    fn dyn_clone(&self) -> Box<dyn ErasedGltfExtensionHandler> {
        Box::new(self.clone())
    }

    fn on_root(
        &mut self,
        load_context: &mut LoadContext<'_>,
        gltf: &gltf::Gltf,
        _settings: &GltfLoaderSettings,
    ) {
        self.loaded = None;
        self.wanted.clear();
        self.seen.clear();
        let Some(body) = gltf.extension_value(EXTENSION) else { return };
        let path = load_context.path().to_string();
        if gltf.document.extensions_required().any(|name| name == EXTENSION) {
            let detail = format!("{EXTENSION} is in extensionsRequired; it is only ever used");
            return self.fault(&path, "file", HelperRule::ExtensionRequiredNotUsed.name(), &detail);
        }
        match read_value(body, gltf.document.nodes().len(), gltf.document.skins().len()) {
            Ok(file) => {
                self.wanted =
                    file.helpers.iter().flat_map(|h| [h.node, h.drivers[0], h.drivers[1]]).collect();
                self.loaded = Some(Arc::new(file));
            }
            Err(e) => self.fault(&path, &e.helper, e.rule.name(), &e.detail),
        }
    }

    fn on_gltf_node(
        &mut self,
        _load_context: &mut LoadContext<'_>,
        gltf_node: &gltf::Node,
        entity: &mut EntityWorldMut,
    ) {
        if self.loaded.is_some() && self.wanted.contains(&gltf_node.index()) {
            self.seen.insert(gltf_node.index());
            entity.insert(HelperNode(gltf_node.index()));
        }
    }

    fn on_scene_completed(
        &mut self,
        load_context: &mut LoadContext<'_>,
        _scene: &gltf::Scene,
        world_root_id: Entity,
        world: &mut World,
    ) {
        let seen = core::mem::take(&mut self.seen);
        let Some(file) = &self.loaded else { return };
        if seen.is_empty() {
            return;
        }
        if seen != self.wanted {
            let mut missing: Vec<usize> = self.wanted.difference(&seen).copied().collect();
            missing.sort_unstable();
            let detail =
                format!("nodes {missing:?} are not in this scene, so none of the scene's helpers run");
            return self.fault(&load_context.path().to_string(), "file", "helper_node_not_in_scene", &detail);
        }
        world.entity_mut(world_root_id).insert(HelperCharacter(file.clone()));
    }
}

/// One helper of an instance: its entity, and where its mesh, drivers and bind are.
#[derive(Debug, Clone)]
struct Built {
    name: String,
    entity: Entity,
    /// The [`Chain`] index of the skinned mesh's entity, of the first driver, of the second.
    mesh: usize,
    drivers: [usize; 2],
    inverse_binds: [Mat4; 2],
    blend: f32,
    pivot: Vec3,
}

/// On a scene root with a [`HelperCharacter`]: the instance's helpers, built the first frame its nodes are in the world.
#[derive(Component)]
pub struct HelperRuntime {
    chain: Chain,
    helpers: Vec<Built>,
    failed: Option<String>,
    refreshed: bool,
}

impl HelperRuntime {
    /// The entity of each helper, in the file's order.
    pub fn entities(&self) -> impl Iterator<Item = Entity> + '_ {
        self.helpers.iter().map(|h| h.entity)
    }

    /// Why the instance stopped for good (a matrix that is not finite), if it did.
    pub fn failure(&self) -> Option<&str> {
        self.failed.as_deref()
    }
}

/// The systems of the helper bones, for ordering against your own.
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub enum HelperSystems {
    /// Builds a [`HelperRuntime`] for each new scene with a [`HelperCharacter`].
    Build,
    /// Reads the skeleton's world matrices from its local transforms.
    Refresh,
    /// Sets the helpers' `Transform`s.
    Drive,
}

/// The helper bones of glTF scenes: registers the glTF hook and the systems. [`ClothPlugin`](crate::ClothPlugin) adds
/// it when it is not there, so a game needs only one of the two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HelperBonesPlugin;

impl Plugin for HelperBonesPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<GltfExtensionHandlers>().init_resource::<ClothFaults>();
        let faults = app.world().resource::<ClothFaults>().clone();
        #[cfg(target_family = "wasm")]
        bevy::tasks::block_on(async {
            app.world_mut()
                .resource_mut::<GltfExtensionHandlers>()
                .0
                .write()
                .await
                .push(Box::new(HelperGltfHandler::new(faults)))
        });
        #[cfg(not(target_family = "wasm"))]
        app.world_mut()
            .resource_mut::<GltfExtensionHandlers>()
            .0
            .write_blocking()
            .push(Box::new(HelperGltfHandler::new(faults)));
        app.register_type::<HelperNode>()
            .register_type::<HelperCharacter>()
            .configure_sets(
                PostUpdate,
                (HelperSystems::Build, HelperSystems::Refresh, HelperSystems::Drive)
                    .chain()
                    .after(AnimationSystems)
                    .before(ClothSystems::Build)
                    .before(TransformSystems::Propagate),
            )
            .add_systems(
                PostUpdate,
                (
                    build_helpers.in_set(HelperSystems::Build),
                    refresh_helpers.in_set(HelperSystems::Refresh),
                    drive_helpers.in_set(HelperSystems::Drive),
                ),
            );
    }
}

type Unbuilt = (Without<HelperRuntime>, Without<HelperRejected>);

fn build_helpers(
    mut commands: Commands,
    roots: Query<(Entity, &HelperCharacter), Unbuilt>,
    children: Query<&Children>,
    parents: Query<&ChildOf>,
    marks: Query<&HelperNode>,
    skinned: Query<&SkinnedMesh>,
    bindposes: Res<Assets<SkinnedMeshInverseBindposes>>,
) {
    for (root, character) in &roots {
        match build_one(&character.0, root, &children, &parents, &marks, &skinned, &bindposes) {
            Ok(runtime) => {
                commands.entity(root).insert(runtime);
            }
            Err(refusal) => {
                error!("helper bones on {root}: {refusal}");
                commands.entity(root).insert(HelperRejected(refusal));
            }
        }
    }
}

fn build_one(
    file: &HelperFile,
    root: Entity,
    children: &Query<&Children>,
    parents: &Query<&ChildOf>,
    marks: &Query<&HelperNode>,
    skinned: &Query<&SkinnedMesh>,
    bindposes: &Assets<SkinnedMeshInverseBindposes>,
) -> Result<HelperRuntime, String> {
    let mut entity_of: HashMap<usize, Entity> = HashMap::new();
    let mut meshes: Vec<(Entity, &SkinnedMesh)> = Vec::new();
    for entity in children.iter_descendants(root) {
        if let Ok(HelperNode(node)) = marks.get(entity) {
            entity_of.insert(*node, entity);
        }
        if let Ok(skin) = skinned.get(entity) {
            meshes.push((entity, skin));
        }
    }
    let mut built = Vec::with_capacity(file.helpers.len());
    let mut groups: Vec<Vec<Entity>> = Vec::with_capacity(file.helpers.len());
    for helper in &file.helpers {
        let name = &helper.name;
        let find = |node: usize| {
            entity_of
                .get(&node)
                .copied()
                .ok_or_else(|| format!("helper {name:?}: node {node} has no entity under the scene root"))
        };
        let (entity, first, second) =
            (find(helper.node)?, find(helper.drivers[0])?, find(helper.drivers[1])?);
        if parents.get(entity).map(ChildOf::parent) != Ok(second) {
            return Err(format!(
                "helper {name:?}: its node is not a child of its second driver's node {}",
                helper.drivers[1]
            ));
        }
        let (mesh, skin) = meshes
            .iter()
            .find(|(_, skin)| skin.joints.contains(&entity))
            .ok_or_else(|| format!("helper {name:?}: no skinned mesh has it as a joint"))?;
        let slot = |e: Entity, which: &str| {
            skin.joints
                .iter()
                .position(|&j| j == e)
                .ok_or_else(|| format!("helper {name:?}: its {which} driver is not a joint of its skin"))
        };
        let (a, b) = (slot(first, "first")?, slot(second, "second")?);
        let ibm = bindposes
            .get(&skin.inverse_bindposes)
            .ok_or_else(|| format!("helper {name:?}: its skin's inverse bind matrices are not loaded"))?;
        if ibm.len() != skin.joints.len() {
            return Err(format!(
                "helper {name:?}: {} inverse bind matrices for {} joints",
                ibm.len(),
                skin.joints.len()
            ));
        }
        built.push(Built {
            name: name.clone(),
            entity,
            mesh: 0,
            drivers: [0, 0],
            inverse_binds: [ibm[a], ibm[b]],
            blend: helper.blend,
            pivot: helper.pivot,
        });
        groups.push(vec![*mesh, first, second]);
    }
    let chain = Chain::build(&groups, parents);
    for (helper, slots) in built.iter_mut().zip(&chain.joints) {
        helper.mesh = slots[0];
        helper.drivers = [slots[1], slots[2]];
    }
    Ok(HelperRuntime { chain, helpers: built, failed: None, refreshed: false })
}

fn refresh_helpers(mut runtimes: Query<(Entity, &mut HelperRuntime)>, transforms: Query<&Transform>) {
    for (root, mut runtime) in &mut runtimes {
        let runtime = &mut *runtime;
        if runtime.failed.is_some() {
            continue;
        }
        runtime.refreshed = false;
        match runtime.chain.refresh(&transforms) {
            Ok(()) => runtime.refreshed = true,
            Err(entity) => warn_once!("helper bones on {root} do not run: {entity} has no Transform"),
        }
    }
}

fn drive_helpers(mut runtimes: Query<(Entity, &mut HelperRuntime)>, mut transforms: Query<&mut Transform>) {
    for (root, mut runtime) in &mut runtimes {
        let runtime = &mut *runtime;
        if runtime.failed.is_some() || !runtime.refreshed {
            continue;
        }
        let mut failure = None;
        for helper in &runtime.helpers {
            let world = &runtime.chain.world;
            let (mesh, first, second) =
                (world[helper.mesh], world[helper.drivers[0]], world[helper.drivers[1]]);
            let inverse = mesh.inverse();
            let global = helper_global(
                inverse * first,
                helper.inverse_binds[0],
                inverse * second,
                helper.inverse_binds[1],
                helper.blend,
                helper.pivot,
            );
            let local = second.inverse() * mesh * global;
            if !local.is_finite() {
                failure = Some(format!("helper {:?} has a local matrix that is not finite", helper.name));
                break;
            }
            if let Ok(mut transform) = transforms.get_mut(helper.entity) {
                *transform = Transform::from_matrix(local);
            }
        }
        if let Some(why) = failure {
            error!("helper bones on {root} stop: {why}");
            runtime.failed = Some(why);
        }
    }
}
