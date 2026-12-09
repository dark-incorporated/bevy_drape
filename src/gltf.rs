//! The glTF hook: reads `DARKINC_xpbd_cloth` while Bevy loads a file and marks what the runtime needs.
//!
//! Bevy 0.20's [`GltfExtensionHandler`] is called for the file's root (before the buffers are loaded, which is why
//! the reader takes the arrays from the GLB's BIN chunk), for each node as its entity is built, and when each scene
//! is complete. The handler reads and checks the extension at the root, marks each cloth's garment node with
//! [`ClothNode`], and puts a [`ClothCharacter`] on a scene's root entity when the scene holds every cloth's node.
//! A file that breaks the specification is logged once with `error!`, naming the cloth, the rule and the field, and
//! recorded in [`ClothFaults`]; it loads as if it had no cloth, because a handler cannot fail a load.

use crate::export;
use crate::runtime::{ClothCharacter, ClothNode};
use crate::stack::ClothStack;
use bevy::asset::LoadContext;
use bevy::ecs::resource::Resource;
use bevy::ecs::world::{EntityWorldMut, World};
use bevy::gltf::extensions::{ErasedGltfExtensionHandler, GltfExtensionHandler};
use bevy::gltf::{GltfLoaderSettings, gltf};
use bevy::log::error;
use std::sync::{Arc, Mutex};

/// A file the hook refused, or a cloth it could not place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClothFault {
    /// The asset path of the glTF.
    pub path: String,
    /// The cloth, or `"file"`.
    pub cloth: String,
    /// The rule's name: the writer's `RULE_*` string, or the step's own `RigRule` name.
    pub rule: String,
    /// What was wrong, with the field.
    pub detail: String,
}

/// The refusals the hook has made, shared between the loader's threads and the app. Tests and tools read it; the
/// log has the same lines.
#[derive(Resource, Debug, Clone, Default)]
pub struct ClothFaults(Arc<Mutex<Vec<ClothFault>>>);

impl ClothFaults {
    /// The refusals so far, oldest first.
    pub fn all(&self) -> Vec<ClothFault> {
        self.0.lock().map(|faults| faults.clone()).unwrap_or_default()
    }

    pub(crate) fn push(&self, fault: ClothFault) {
        if let Ok(mut faults) = self.0.lock() {
            faults.push(fault);
        }
    }
}

/// The glTF extension handler of this crate. [`ClothPlugin`](crate::ClothPlugin) registers it; it holds the state of
/// one load and Bevy clones it for each.
#[derive(Clone, Default)]
pub struct ClothGltfHandler {
    faults: ClothFaults,
    loaded: Option<Arc<ClothStack>>,
    /// The glTF node of each cloth, in stepping order.
    nodes: Vec<usize>,
    /// The cloths whose node has been seen in the scene being built.
    seen: Vec<bool>,
}

impl ClothGltfHandler {
    /// A handler that records its refusals in `faults`.
    pub fn new(faults: ClothFaults) -> Self {
        Self { faults, ..Self::default() }
    }

    fn fault(&self, path: &str, cloth: &str, rule: &str, detail: &str) {
        error!("{path}: {} is ignored: cloth {cloth:?}: {rule}: {detail}", export::EXTENSION);
        self.faults.push(ClothFault {
            path: path.to_owned(),
            cloth: cloth.to_owned(),
            rule: rule.to_owned(),
            detail: detail.to_owned(),
        });
    }
}

impl GltfExtensionHandler for ClothGltfHandler {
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
        self.nodes.clear();
        self.seen.clear();
        let path = load_context.path().to_string();
        let file = match export::read(gltf) {
            Ok(Some(file)) => file,
            Ok(None) => return,
            Err(e) => return self.fault(&path, &e.cloth, e.rule.name(), &e.detail),
        };
        let nodes: Vec<usize> = file.cloths.iter().map(|c| c.node).collect();
        match ClothStack::new(file.cloths, file.surface) {
            Ok(stack) => {
                self.seen = vec![false; nodes.len()];
                self.nodes = nodes;
                self.loaded = Some(Arc::new(stack));
            }
            Err(crate::stack::ClothError::Kernel(crate::kernel::KernelError::Rig(e))) => {
                self.fault(&path, &e.cloth, e.rule.name(), &e.detail)
            }
            Err(other) => self.fault(&path, "file", "cloth_stack", &other.to_string()),
        }
    }

    fn on_gltf_node(
        &mut self,
        _load_context: &mut LoadContext<'_>,
        gltf_node: &gltf::Node,
        entity: &mut EntityWorldMut,
    ) {
        let Some(cloth) = self.nodes.iter().position(|&n| n == gltf_node.index()) else { return };
        if self.loaded.is_none() {
            return;
        }
        self.seen[cloth] = true;
        entity.insert(ClothNode(cloth));
    }

    fn on_scene_completed(
        &mut self,
        load_context: &mut LoadContext<'_>,
        _scene: &gltf::Scene,
        world_root_id: bevy::ecs::entity::Entity,
        world: &mut World,
    ) {
        let seen = core::mem::replace(&mut self.seen, vec![false; self.nodes.len()]);
        let Some(stack) = &self.loaded else { return };
        if seen.iter().all(|s| !s) {
            return;
        }
        if let Some(missing) = seen.iter().position(|s| !s) {
            let path = load_context.path().to_string();
            let name = stack.layers()[missing].cloth.name.clone();
            let detail = format!(
                "node {} of the cloth is not in this scene, so none of the scene's cloths run",
                self.nodes[missing]
            );
            self.fault(&path, &name, "cloth_node_not_in_scene", &detail);
            return;
        }
        world.entity_mut(world_root_id).insert(ClothCharacter(stack.clone()));
    }
}
