//! The vertex attributes `golem_mcp` writes beside glTF's own, registered so that Bevy's glTF loader reads them.
//!
//! A character built by `golem_mcp`'s `create_character_base` carries `_GOLEM_HM08` on its `Body`, `Teeth`, `Tongue`
//! and `Lashes` meshes, and so does every file made from it (made up, dressed, animated). Bevy 0.20's loader drops
//! an attribute it was not given and logs `Unknown vertex attribute _GOLEM_HM08` once for every primitive that
//! carries it. The file keeps the attribute because golem's own tools read it back from the files they return
//! (`apply_face_makeup_and_eyes` places the lips, cheeks and eyelids on the skin through it), so the game registers it.
//!
//! The loader takes its attributes once, from the [`GltfPlugin`] the app is built with, and no plugin can add one
//! afterwards; so the registration is a method on `GltfPlugin`:
//!
//! ```
//! use bevy::gltf::GltfPlugin;
//! use bevy_drape::GolemAttributes;
//!
//! let gltf = GltfPlugin::default().with_golem_attributes(); // DefaultPlugins.set(gltf) in a game
//! ```

use bevy::gltf::GltfPlugin;
use bevy::mesh::{MeshVertexAttribute, VertexFormat};

/// `_GOLEM_HM08`: each vertex's index in MPFB2's `hm08` base mesh, which golem writes as a glTF `FLOAT` `SCALAR`
/// (`golem_blender.human.glb.HM08_ATTRIBUTE`): a whole number below 19,158, exact in an `f32`. A vertex split along a
/// UV seam repeats its index. The format must stay the file's: Bevy panics on a value of another format.
///
/// The id is `GOLEMHM` and `0x08` in ASCII. Chosen: Bevy's own attributes count up from 0, and its documentation asks
/// a custom attribute for a large id that nothing else picks.
pub const ATTRIBUTE_GOLEM_HM08: MeshVertexAttribute =
    MeshVertexAttribute::new("_GOLEM_HM08", 0x474F_4C45_4D48_4D08, VertexFormat::Float32);

/// The key Bevy's loader finds `_GOLEM_HM08` under: the glTF name without its leading underscore. The `gltf` crate
/// strips the underscore when it parses a custom semantic (`gltf-json` 1.4.1, `Semantic::Extras`), and Bevy 0.20 looks
/// the stripped name up, though `add_custom_vertex_attribute`'s documentation asks for the name as the file has it;
/// Bevy's own example writes `__BARYCENTRIC` in its file to register `_BARYCENTRIC` (bevyengine/bevy pull 17422).
/// Registered under `_GOLEM_HM08` on Bevy 0.20.1, the attribute is still dropped with the warning (measured); if Bevy
/// starts looking the name up as the file has it, `tests/golem_attributes.rs` fails, because it loads a file and reads
/// the attribute back from the mesh.
const GOLEM_HM08_KEY: &str = "GOLEM_HM08";

/// Registers `golem_mcp`'s vertex attributes on Bevy's glTF plugin.
pub trait GolemAttributes {
    /// The plugin with [`ATTRIBUTE_GOLEM_HM08`] registered, so a file's `_GOLEM_HM08` loads into it.
    fn with_golem_attributes(self) -> Self;
}

impl GolemAttributes for GltfPlugin {
    fn with_golem_attributes(self) -> Self {
        self.add_custom_vertex_attribute(GOLEM_HM08_KEY, ATTRIBUTE_GOLEM_HM08)
    }
}
