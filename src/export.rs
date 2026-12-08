//! The `DARKINC_xpbd_cloth` glTF extension, read: what `golem_mcp`'s `cloth_export.py` writes into a dressed GLB.
//!
//! The extension sits at the root of the glTF, in `extensionsUsed` and never in `extensionsRequired`. Its JSON
//! names accessors; the arrays live in the GLB's BIN chunk, which the loader hands to a handler at
//! [`on_root`](bevy::gltf::extensions::GltfExtensionHandler::on_root), before it loads the buffers. A file is read
//! whole or refused whole: a malformed cloth is an [`ExportError`] naming the cloth, the rule and the field, and
//! the handler loads the garment without any of the file's cloths.
//!
//! The rule names are the writer's and reader's own (`RULE_*` in `cloth_export.py`, the same strings): a file
//! `golem_mcp` refuses is refused here under the same name. This reader is stricter in one way only: it builds a
//! [`Rig`](crate::Rig) of each cloth, whose own rules (`zero_rest_length`, `tether_anchor_not_pinned`, ...) are the
//! reference's.
//!
//! Every length is in the file's units and every point in the file's frame (the render mesh's own), which are the
//! units and frame the game's world uses when the glTF scene is spawned unscaled; [`FileCloth`] documents each
//! array.

use crate::bones::{GarmentBones, NO_PARTICLE, STENCIL_MAX, STENCIL_MIN};
use crate::rig::RigArrays;
use bevy::gltf::gltf::{self, accessor::DataType, accessor::Dimensions, buffer::Source};
use core::fmt;
use std::collections::HashMap;

/// The extension's name.
pub const EXTENSION: &str = "DARKINC_xpbd_cloth";
/// The only `specVersion` this reads.
pub const SPEC_VERSION: &str = "4.3";
/// The versions an earlier golem wrote, refused as [`ExportRule::SpecVersionSuperseded`]: `dress_character` writes the
/// file again in [`SPEC_VERSION`]. 4.2 had no ceiling, so a cloth under a later skinned layer (a dress under a belt)
/// crossed it (`Ladvien/golem_mcp` issue 327); 4.1 gave a capsule one radius, where 4.2 gives each end its own (a
/// tapered capsule: `Ladvien/golem_mcp` issue 241, the hand); 4.0 put a skin row's plane at the mean of its candidates'
/// planes, ignoring the groove they make (`Ladvien/golem_mcp` issue 321: in an armpit the plane stood up to 2.8
/// standoffs off the skin), 3.0 had no garment bones, 2.0 gave each skin row one triangle fixed at the draft, 1.0 a
/// blended normal per row.
pub const SUPERSEDED_SPEC_VERSIONS: [&str; 6] = ["1.0", "2.0", "3.0", "4.0", "4.1", "4.2"];
/// Substeps a second the file's step runs at: 8 substeps of 1/480 s a 60 Hz frame.
pub const SUBSTEP_HZ: u64 = 480;
/// Substeps in a frame the file names.
pub const SUBSTEPS_PER_FRAME: u64 = 8;
/// Passes of every constraint a substep the file names.
pub const ITERATIONS_PER_SUBSTEP: u64 = 1;
/// A `binding` row with no particle or no triangle.
pub const NONE: u32 = 0xFFFF_FFFF;

/// Most particles in one cloth. Chosen in the plan (section 7.4).
pub const MAX_PARTICLES_PER_CLOTH: usize = 2048;
/// Most particles in all the cloths of a file.
pub const MAX_PARTICLES_PER_CHARACTER: usize = 4096;
/// Most distance constraints in one cloth.
pub const MAX_DISTANCE_CONSTRAINTS_PER_CLOTH: usize = 16384;
/// Most bend stencils in one cloth.
pub const MAX_BEND_STENCILS_PER_CLOTH: usize = 8192;
/// Most capsules in one cloth.
pub const MAX_CAPSULES_PER_CLOTH: usize = 32;
/// Most cloths in a file.
pub const MAX_CLOTHS_PER_FILE: usize = 8;
/// Most vertices in the skin surface the backstop rows read.
pub const MAX_SURFACE_VERTICES: usize = 131_072;
/// Most triangles in the skin surface.
pub const MAX_SURFACE_TRIANGLES: usize = 262_144;
/// Most distinct cloths one cloth's backstop reads.
pub const MAX_LAYERS_BELOW_CLOTH: usize = 4;
/// Most joints in a skin a cloth is on: Bevy 0.20's `MAX_JOINTS` (`bevy_pbr` 0.20.1 `src/render/skin.rs` line 28, which
/// `bevy_gltf`'s loader repeats), the joints one skinned mesh is drawn with. Bevy's loader only warns past it; golem
/// refuses such a file when it writes it (`garment_bones.MAX_JOINTS_PER_SKIN`), and so does this reader.
pub const MAX_JOINTS_PER_SKIN: usize = 256;
/// A skinning matrix (a joint's world matrix times its inverse bind matrix) has unit scale within this: each of
/// its columns is 1 long to this. The writer holds the three singular values to it; the columns are the cheap
/// check a frame can afford.
pub const SCALE_TOL: f32 = 1.0e-3;

/// Which rule a file broke. [`ExportRule::name`] is the writer's `RULE_*` string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExportRule {
    /// More than [`MAX_PARTICLES_PER_CLOTH`] particles in a cloth.
    TooManyParticles,
    /// More than [`MAX_PARTICLES_PER_CHARACTER`] particles in the file.
    TooManyParticlesInCharacter,
    /// More than [`MAX_DISTANCE_CONSTRAINTS_PER_CLOTH`] distance constraints.
    TooManyDistanceConstraints,
    /// More than [`MAX_BEND_STENCILS_PER_CLOTH`] bend stencils.
    TooManyBendStencils,
    /// More than [`MAX_CAPSULES_PER_CLOTH`] capsules.
    TooManyCapsules,
    /// A capsule whose radii differ by its length or more: one end sphere holds the other, and there is no cone.
    CapsuleEndInsideOther,
    /// More than [`MAX_CLOTHS_PER_FILE`] cloths.
    TooManyCloths,
    /// A backstop reads more than [`MAX_LAYERS_BELOW_CLOTH`] cloths.
    TooManyLayersBelow,
    /// A skinning matrix with a scale.
    SkinningMatrixNotUnitScale,
    /// A joint index outside the skin.
    JointOutsideSkin,
    /// An index outside the array it names.
    IndexOutsideItsArray,
    /// A negative rest length.
    NegativeRestLength,
    /// An inverse mass below 0.
    NegativeInverseMass,
    /// A NaN or an infinity.
    NonFinite,
    /// An accessor the JSON does not have, or names but the file does not.
    MissingAccessor,
    /// An accessor of another component type or shape than the field's.
    AccessorTypeMismatch,
    /// An accessor whose bytes are not in the GLB's BIN chunk.
    AccessorNotInTheGlbChunk,
    /// A sparse or strided accessor.
    AccessorIsSparseOrStrided,
    /// A `specVersion` this does not read.
    UnknownSpecVersion,
    /// A `specVersion` an earlier golem wrote ([`SUPERSEDED_SPEC_VERSIONS`]): re-dress the character to upgrade.
    SpecVersionSuperseded,
    /// A `solver` step that is not the reference's.
    SolverIsNotTheReferenceStep,
    /// Arrays of one group with different row counts.
    RowsDisagree,
    /// Tether, max-distance or backstop rows that are not one per free particle.
    RowsNotOnePerFreeParticle,
    /// Colour ends that do not ascend strictly to the row count.
    ColourEndsInvalid,
    /// A backstop that reads a cloth that is not before it.
    BackstopClothNotInner,
    /// Backstop rows that are not each on the skin or on a cloth below, once.
    BackstopRowsNotPartitioned,
    /// A cloth naming a skin the file does not have.
    ClothNamesNoSkin,
    /// An extension in `extensionsRequired`.
    ExtensionRequiredNotUsed,
    /// Backstop skin rows, or a ceiling, with no skin surface in the file.
    SurfaceMissing,
    /// A ceiling row on a pinned particle (spec 4.3).
    CeilingOnPinnedParticle,
    /// Ceiling rows on a cloth with no backstop (spec 4.3).
    CeilingWithoutBackstop,
    /// A cloth that reads the skin surface and is on another skin than it.
    SurfaceSkinDiffers,
    /// A skin surface that no cloth reads.
    SurfaceNotReadByAnyCloth,
    /// A skin surface with more vertices or triangles than a loader holds.
    SurfaceTooBig,
    /// A negative standoff.
    NegativeStandoff,
    /// A pick quantum or vertex normal limit that is not a positive number.
    SurfaceConstantInvalid,
    /// A cloth that reads no triangle of the skin surface, or more than it has.
    SurfaceTrianglesInvalid,
    /// A bone's stencil holds more than [`STENCIL_MAX`] particles.
    BoneStencilOverLimit,
    /// A bone's stencil holds fewer than [`STENCIL_MIN`] particles, names its own bone's particle, or has rows past its
    /// count that are not `0xFFFFFFFF` and `(0, 0, 0)`.
    BoneStencilMalformed,
    /// A bone's node is not a joint of its cloth's skin.
    BoneNodeNotInSkin,
    /// A node that is two bones, in one cloth or in two.
    BoneNodeRepeated,
    /// A cloth's skin with more than [`MAX_JOINTS_PER_SKIN`] joints (golem's `garment_bones.RULE_SKIN_OVER_LIMIT`).
    SkinOverJointLimit,
    /// An animation of the file keys a garment bone, which the cloth drives. (This reader's own rule.)
    GarmentBoneKeyed,
    /// The extension's JSON is not the shape the spec gives it. (This reader's own rule.)
    Malformed,
    /// A cloth's node is not a single-primitive mesh skinned by the cloth's skin, or the binding does not have a
    /// row for each of its vertices. (This reader's own rule.)
    GarmentMismatch,
}

impl ExportRule {
    /// The writer's name for the rule (`RULE_*` in `cloth_export.py`); [`ExportRule::Malformed`] is this
    /// reader's own.
    pub fn name(self) -> &'static str {
        match self {
            Self::TooManyParticles => "too_many_particles",
            Self::TooManyParticlesInCharacter => "too_many_particles_in_character",
            Self::TooManyDistanceConstraints => "too_many_distance_constraints",
            Self::TooManyBendStencils => "too_many_bend_stencils",
            Self::TooManyCapsules => "too_many_capsules",
            Self::CapsuleEndInsideOther => "capsule_end_sphere_inside_other",
            Self::TooManyCloths => "too_many_cloths",
            Self::TooManyLayersBelow => "too_many_layers_below",
            Self::SkinningMatrixNotUnitScale => "skinning_matrix_not_unit_scale",
            Self::JointOutsideSkin => "joint_outside_skin",
            Self::IndexOutsideItsArray => "index_outside_its_array",
            Self::NegativeRestLength => "negative_rest_length",
            Self::NegativeInverseMass => "negative_inverse_mass",
            Self::NonFinite => "non_finite",
            Self::MissingAccessor => "missing_accessor",
            Self::AccessorTypeMismatch => "accessor_type_mismatch",
            Self::AccessorNotInTheGlbChunk => "accessor_not_in_the_glb_chunk",
            Self::AccessorIsSparseOrStrided => "accessor_is_sparse_or_strided",
            Self::UnknownSpecVersion => "unknown_spec_version",
            Self::SolverIsNotTheReferenceStep => "solver_is_not_the_reference_step",
            Self::RowsDisagree => "rows_disagree",
            Self::RowsNotOnePerFreeParticle => "rows_not_one_per_free_particle",
            Self::ColourEndsInvalid => "colour_ends_invalid",
            Self::BackstopClothNotInner => "backstop_cloth_not_inner",
            Self::BackstopRowsNotPartitioned => "backstop_rows_not_partitioned",
            Self::ClothNamesNoSkin => "cloth_names_no_skin",
            Self::ExtensionRequiredNotUsed => "extension_required_not_used",
            Self::SurfaceMissing => "backstop_surface_missing",
            Self::CeilingOnPinnedParticle => "ceiling_on_pinned_particle",
            Self::CeilingWithoutBackstop => "ceiling_without_backstop",
            Self::SurfaceSkinDiffers => "surface_skin_differs",
            Self::SurfaceNotReadByAnyCloth => "surface_not_read_by_any_cloth",
            Self::SurfaceTooBig => "surface_too_big",
            Self::NegativeStandoff => "negative_standoff",
            Self::SurfaceConstantInvalid => "surface_constant_invalid",
            Self::SurfaceTrianglesInvalid => "surface_triangles_invalid",
            Self::SpecVersionSuperseded => "spec_version_superseded",
            Self::BoneStencilOverLimit => "bone_stencil_over_limit",
            Self::BoneStencilMalformed => "bone_stencil_malformed",
            Self::BoneNodeNotInSkin => "bone_node_not_in_skin",
            Self::BoneNodeRepeated => "bone_node_repeated",
            Self::SkinOverJointLimit => "cloth_skin_over_joint_limit",
            Self::GarmentBoneKeyed => "garment_bone_keyed",
            Self::Malformed => "malformed_extension",
            Self::GarmentMismatch => "garment_does_not_match_cloth",
        }
    }
}

/// A file the reader refuses: the cloth (or `"file"`), the rule and what was wrong, with the field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportError {
    /// The cloth's name, or `"file"` for what is not one cloth's.
    pub cloth: String,
    /// The rule.
    pub rule: ExportRule,
    /// What was wrong, naming the field.
    pub detail: String,
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cloth {:?}: {}: {}", self.cloth, self.rule.name(), self.detail)
    }
}

impl std::error::Error for ExportError {}

fn refuse(cloth: &str, rule: ExportRule, detail: impl Into<String>) -> ExportError {
    ExportError { cloth: cloth.to_owned(), rule, detail: detail.into() }
}

/// What every cloth of a file shares: the world's gravity in the file's axes and units (length per second
/// squared) and the damping per second. The step is the reference's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solver {
    /// Gravity, file units per second squared.
    pub gravity: [f32; 3],
    /// Linear damping, 1/s.
    pub damping_per_s: f32,
}

/// The backstop rows that lie on the skin: each reads the nearest triangle of the file's [`SkinSurface`] to its particle,
/// picked every frame (`surface`).
///
/// `A` rows of the backstop's `K`. The other rows read a cloth below ([`SimRow`]); each of the `K` is in one list, once.
#[derive(Debug, Clone, PartialEq)]
pub struct BackstopSkin {
    /// How many of the surface's first triangles the cloth reads: the layers beneath it. At least 1, at most the
    /// surface's.
    pub surface_triangles: u32,
    /// The row of the backstop (`0..K`) each skin row is, `A`.
    pub rows: Vec<u32>,
    /// How far the plane stands out along its normal, file units, `A`.
    pub standoff: Vec<f32>,
}

/// The skin surface every cloth's skin rows read, once for the file: the vertices of the body and of the skinned layers
/// below the cloths, posed as the body mesh is, and the triangles over them.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinSurface {
    /// The glTF skin whose joints [`joints`](Self::joints) index; every cloth that reads the surface is on it.
    pub skin: usize,
    /// The width of the band of distances, nearest triangle to farthest, over which a candidate's weight falls from 1 to 0,
    /// file units. The writer gives the dressing's millimetre in the file's unit.
    pub pick_band: f32,
    /// The shortest sum of area-weighted normals that is a vertex normal, file units squared.
    pub normal_area_min: f32,
    /// The vertices at rest, in the rest model space, `V`.
    pub position: Vec<[f32; 3]>,
    /// The skin joints (slots of the skin) that carry each vertex, `V`.
    pub joints: Vec<[u16; 4]>,
    /// Their weights, `V`.
    pub weights: Vec<[f32; 4]>,
    /// The triangles over the vertices, wound outward, `T`.
    pub triangles: Vec<[u32; 3]>,
}

/// A backstop row that reads the surface of a cloth below instead of the skin.
#[derive(Debug, Clone, PartialEq)]
pub struct SimRow {
    /// The row of the backstop (`0..K`) this replaces.
    pub row: u32,
    /// The cloth below, earlier in the file's list.
    pub cloth: u32,
    /// The triangle of that cloth's `triangles` it reads.
    pub triangle: u32,
    /// The barycentric coordinates of the point in the triangle.
    pub weights: [f32; 3],
    /// How far the surface point is moved out along the normal, file units.
    pub standoff: f32,
}

/// A capsule on a joint, its end points in the rest model space.
#[derive(Debug, Clone, PartialEq)]
pub struct CapsuleSkin {
    /// The joint's slot in the cloth's skin.
    pub joint: u16,
    /// One end.
    pub a: [f32; 3],
    /// The other end.
    pub b: [f32; 3],
}

/// A sphere on a joint, its centre in the rest model space.
#[derive(Debug, Clone, PartialEq)]
pub struct SphereSkin {
    /// The joint's slot in the cloth's skin.
    pub joint: u16,
    /// The centre.
    pub centre: [f32; 3],
}

/// How every vertex of the garment's render mesh follows the cloth: a particle, a proxy triangle, or its own skin.
#[derive(Debug, Clone, PartialEq)]
pub struct Binding {
    /// The particle a vertex is, or [`NONE`].
    pub particle: Vec<u32>,
    /// Else the proxy triangle that places it, or [`NONE`] where it keeps its own skin weights.
    pub triangle: Vec<u32>,
    /// The barycentric coordinates in that triangle.
    pub barycentric: Vec<[f32; 3]>,
    /// The height along the triangle's unit normal, file units.
    pub offset: Vec<f32>,
}

/// The surface a cloth's ceiling rows read (spec 4.3): the skinned layers worn over the cloth within reach, wound
/// inward, carried by the cloth's skin.
#[derive(Debug, Clone, PartialEq)]
pub struct CeilingSurface {
    /// The vertices at rest, `V`.
    pub position: Vec<[f32; 3]>,
    /// The skin joints that carry each, `V`.
    pub joints: Vec<[u16; 4]>,
    /// Their weights, `V`.
    pub weights: Vec<[f32; 4]>,
    /// The triangles over the vertices, wound inward.
    pub triangles: Vec<[u32; 3]>,
}

/// One cloth as the file holds it.
#[derive(Debug, Clone, PartialEq)]
pub struct FileCloth {
    /// The cloth's name, as the writer gave it.
    pub name: String,
    /// The glTF node of the garment's mesh.
    pub node: usize,
    /// The outfit layer the cloth belongs to.
    pub layer: usize,
    /// The glTF skin whose joints the slots below index.
    pub skin: usize,
    /// The step's arrays, with the solver's gravity and damping filled in. Validated by [`Rig::new`](crate::Rig::new)
    /// later: [`read`] checks what the file format promises.
    pub rig: RigArrays<f32>,
    /// The cloth after the evaluator's settle, `N`, if the file has it.
    pub settled: Option<Vec<[f32; 3]>>,
    /// The skin joints that carry each particle, `N`.
    pub pin_joints: Vec<[u16; 4]>,
    /// Their weights, `N`.
    pub pin_weights: Vec<[f32; 4]>,
    /// The proxy's triangles over particles, `T`.
    pub triangles: Vec<[u32; 3]>,
    /// The backstop rows that lie on the skin, if the cloth has any.
    pub backstop: Option<BackstopSkin>,
    /// The backstop rows that read a cloth below.
    pub sim_rows: Vec<SimRow>,
    /// The capsules, their joints and end points.
    pub capsules: Vec<CapsuleSkin>,
    /// The spheres, their joints and centres.
    pub spheres: Vec<SphereSkin>,
    /// The surface the ceiling rows (`rig.ceiling_particle`) read, if the cloth has any.
    pub ceiling: Option<CeilingSurface>,
    /// The binding of the garment mesh's vertices: where the reference solver puts each one (a game draws the mesh
    /// through its skin, which the garment bones carry).
    pub binding: Binding,
    /// The garment bones the cloth drives. The reader fills in each bone's skin slot.
    pub bones: GarmentBones,
}

/// The extension, read: the shared solver and the cloths in stepping order.
#[derive(Debug, Clone, PartialEq)]
pub struct ClothFile {
    /// What every cloth shares.
    pub solver: Solver,
    /// The skin surface the cloths' skin rows read, if any does.
    pub surface: Option<SkinSurface>,
    /// The cloths, inner first.
    pub cloths: Vec<FileCloth>,
}

/// A component type of an accessor.
trait Component: Copy {
    const TYPE: DataType;
    const WIDTH: usize;
    fn from_le(bytes: &[u8]) -> Self;
}

impl Component for f32 {
    const TYPE: DataType = DataType::F32;
    const WIDTH: usize = 4;
    fn from_le(bytes: &[u8]) -> Self {
        f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}
impl Component for u32 {
    const TYPE: DataType = DataType::U32;
    const WIDTH: usize = 4;
    fn from_le(bytes: &[u8]) -> Self {
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}
impl Component for u16 {
    const TYPE: DataType = DataType::U16;
    const WIDTH: usize = 2;
    fn from_le(bytes: &[u8]) -> Self {
        u16::from_le_bytes([bytes[0], bytes[1]])
    }
}

fn dimensions_of(width: usize) -> Dimensions {
    match width {
        1 => Dimensions::Scalar,
        2 => Dimensions::Vec2,
        3 => Dimensions::Vec3,
        _ => Dimensions::Vec4,
    }
}

/// The glTF being read, and the BIN chunk its accessors point into.
struct Blob<'a> {
    gltf: &'a gltf::Gltf,
}

impl Blob<'_> {
    /// The bytes of accessor `index`, its count, after the checks that make them readable: the type, the shape, no
    /// sparse part, no stride, and inside the GLB's BIN chunk.
    fn bytes<T: Component>(
        &self,
        cloth: &str,
        field: &str,
        index: usize,
        width: usize,
    ) -> Result<(&[u8], usize), ExportError> {
        let Some(accessor) = self.gltf.document.accessors().nth(index) else {
            return Err(refuse(
                cloth,
                ExportRule::MissingAccessor,
                format!("{field}: accessor {index} does not exist"),
            ));
        };
        if accessor.data_type() != T::TYPE
            || accessor.dimensions() != dimensions_of(width)
            || accessor.normalized()
        {
            return Err(refuse(
                cloth,
                ExportRule::AccessorTypeMismatch,
                format!(
                    "{field}: accessor {index} is {:?} of {:?}, expected {:?} of {:?}",
                    accessor.dimensions(),
                    accessor.data_type(),
                    dimensions_of(width),
                    T::TYPE
                ),
            ));
        }
        let Some(view) = accessor.view().filter(|_| accessor.sparse().is_none()) else {
            return Err(refuse(
                cloth,
                ExportRule::AccessorIsSparseOrStrided,
                format!("{field}: accessor {index} is sparse or has no buffer view"),
            ));
        };
        if view.stride().is_some() {
            return Err(refuse(
                cloth,
                ExportRule::AccessorIsSparseOrStrided,
                format!("{field}: accessor {index}'s buffer view is strided"),
            ));
        }
        let (Source::Bin, Some(blob)) = (view.buffer().source(), self.gltf.blob.as_deref()) else {
            return Err(refuse(
                cloth,
                ExportRule::AccessorNotInTheGlbChunk,
                format!("{field}: accessor {index} is not in the GLB's BIN chunk"),
            ));
        };
        let start = view.offset() + accessor.offset();
        let need = accessor.count() * width * T::WIDTH;
        if accessor.offset() + need > view.length() || start + need > blob.len() {
            return Err(refuse(
                cloth,
                ExportRule::AccessorNotInTheGlbChunk,
                format!("{field}: accessor {index} runs past its buffer view or the BIN chunk"),
            ));
        }
        Ok((&blob[start..start + need], accessor.count()))
    }

    fn rows<T: Component, const W: usize>(
        &self,
        cloth: &str,
        field: &str,
        index: usize,
    ) -> Result<Vec<[T; W]>, ExportError> {
        let (bytes, count) = self.bytes::<T>(cloth, field, index, W)?;
        let mut out = Vec::with_capacity(count);
        for row in bytes.chunks_exact(W * T::WIDTH) {
            out.push(core::array::from_fn(|k| T::from_le(&row[k * T::WIDTH..])));
        }
        Ok(out)
    }

    fn scalars<T: Component>(&self, cloth: &str, field: &str, index: usize) -> Result<Vec<T>, ExportError> {
        let (bytes, _) = self.bytes::<T>(cloth, field, index, 1)?;
        Ok(bytes.chunks_exact(T::WIDTH).map(|b| T::from_le(b)).collect())
    }
}

/// One cloth's JSON and the file it is read from.
struct Reader<'a> {
    source: Blob<'a>,
    json: &'a gltf::json::Value,
    name: &'a str,
}

impl Reader<'_> {
    fn index(&self, path: &str) -> Result<Option<usize>, ExportError> {
        let mut node = self.json;
        for key in path.split('.') {
            match node.get(key) {
                Some(next) => node = next,
                None => return Ok(None),
            }
        }
        node.as_u64().map(|v| Some(v as usize)).ok_or_else(|| {
            refuse(self.name, ExportRule::MissingAccessor, format!("{path} is {node}, not an accessor index"))
        })
    }

    fn optional_rows<T: Component, const W: usize>(
        &self,
        path: &str,
    ) -> Result<Option<Vec<[T; W]>>, ExportError> {
        self.index(path)?.map(|i| self.source.rows::<T, W>(self.name, path, i)).transpose()
    }

    fn optional_scalars<T: Component>(&self, path: &str) -> Result<Option<Vec<T>>, ExportError> {
        self.index(path)?.map(|i| self.source.scalars::<T>(self.name, path, i)).transpose()
    }

    fn rows<T: Component, const W: usize>(&self, path: &str) -> Result<Vec<[T; W]>, ExportError> {
        self.optional_rows(path)?.ok_or_else(|| {
            refuse(self.name, ExportRule::MissingAccessor, format!("{path} and its group are missing"))
        })
    }

    fn scalars<T: Component>(&self, path: &str) -> Result<Vec<T>, ExportError> {
        self.optional_scalars(path)?.ok_or_else(|| {
            refuse(self.name, ExportRule::MissingAccessor, format!("{path} and its group are missing"))
        })
    }
}

/// A group of optional accessors: all there or all absent.
fn group_present(reader: &Reader<'_>, paths: &[&str]) -> Result<bool, ExportError> {
    let mut have = Vec::new();
    let mut absent = Vec::new();
    for path in paths {
        if reader.index(path)?.is_some() {
            have.push(*path);
        } else {
            absent.push(*path);
        }
    }
    match (have.first(), absent.first()) {
        (None, _) => Ok(false),
        (Some(_), None) => Ok(true),
        (Some(have), Some(absent)) => Err(refuse(
            reader.name,
            ExportRule::MissingAccessor,
            format!("{absent} is missing; its group {have} is there"),
        )),
    }
}

fn disagree(name: &str, counts: &[(&str, usize)]) -> Result<(), ExportError> {
    let first = counts.first().map_or(0, |c| c.1);
    if counts.iter().any(|c| c.1 != first) {
        return Err(refuse(name, ExportRule::RowsDisagree, format!("{counts:?}")));
    }
    Ok(())
}

fn finite(name: &str, field: &str, values: impl IntoIterator<Item = f32>) -> Result<(), ExportError> {
    if values.into_iter().all(f32::is_finite) {
        Ok(())
    } else {
        Err(refuse(name, ExportRule::NonFinite, format!("{field} holds a NaN or an infinity")))
    }
}

fn flat3(rows: &[[f32; 3]]) -> impl Iterator<Item = f32> + '_ {
    rows.iter().flatten().copied()
}

fn flat4(rows: &[[f32; 4]]) -> impl Iterator<Item = f32> + '_ {
    rows.iter().flatten().copied()
}

fn index_in(
    name: &str,
    field: &str,
    values: impl IntoIterator<Item = u32>,
    bound: usize,
    none_allowed: bool,
) -> Result<(), ExportError> {
    let worst =
        values.into_iter().filter(|&v| !(none_allowed && v == NONE)).filter(|&v| v as usize >= bound).max();
    match worst {
        Some(v) => Err(refuse(
            name,
            ExportRule::IndexOutsideItsArray,
            format!("{field} names {v}, and there are {bound} to name"),
        )),
        None => Ok(()),
    }
}

fn joints_in(
    name: &str,
    field: &str,
    skin: usize,
    values: impl IntoIterator<Item = u16>,
    joints: usize,
) -> Result<(), ExportError> {
    match values.into_iter().filter(|&v| v as usize >= joints).max() {
        Some(v) => Err(refuse(
            name,
            ExportRule::JointOutsideSkin,
            format!("{field} names joint {v}, and skin {skin} has {joints}"),
        )),
        None => Ok(()),
    }
}

fn colour_ends(name: &str, field: &str, ends: &[u32], rows: usize) -> Result<(), ExportError> {
    let ascends = ends.first().is_some_and(|&e| e > 0) && ends.windows(2).all(|w| w[0] < w[1]);
    if ascends && ends.last().copied().map(|e| e as usize) == Some(rows) {
        Ok(())
    } else {
        let head: Vec<u32> = ends.iter().copied().take(8).collect();
        Err(refuse(
            name,
            ExportRule::ColourEndsInvalid,
            format!("{field} must ascend strictly and end at {rows}, got {head:?}"),
        ))
    }
}

/// A cloth's bones block, as golem's `_check_bones` checks it: a bone's particle is the cloth's, its stencil holds
/// [`STENCIL_MIN`] to [`STENCIL_MAX`] particles of the cloth in its first `stencilCount` rows, its own particle not among
/// them, and `0xFFFFFFFF` with a zero rest offset in the rows past them.
fn check_stencils(name: &str, bones: &GarmentBones, particles: usize) -> Result<(), ExportError> {
    let count = bones.len();
    if bones.stencil.len() != STENCIL_MAX * count {
        return Err(refuse(
            name,
            ExportRule::RowsDisagree,
            format!(
                "bones.stencil has {} rows for {count} bones, and a bone has {STENCIL_MAX}",
                bones.stencil.len()
            ),
        ));
    }
    index_in(name, "bones.particle", bones.particle.iter().copied(), particles, false)?;
    if let Some(g) = (0..count).find(|&g| bones.stencil_count[g] as usize > STENCIL_MAX) {
        return Err(refuse(
            name,
            ExportRule::BoneStencilOverLimit,
            format!(
                "bone {g} (node {}) has {} particles in its stencil, at most {STENCIL_MAX}",
                bones.node[g], bones.stencil_count[g]
            ),
        ));
    }
    let used = |g: usize| g * STENCIL_MAX..g * STENCIL_MAX + bones.stencil_count[g] as usize;
    index_in(
        name,
        "bones.stencil",
        (0..count).flat_map(|g| bones.stencil[used(g)].iter().copied()),
        particles,
        false,
    )?;
    for g in 0..count {
        let rows = used(g);
        let padding = rows.end..(g + 1) * STENCIL_MAX;
        let why = if rows.len() < STENCIL_MIN {
            Some(format!("holds fewer than {STENCIL_MIN} particles, which its rotation needs"))
        } else if bones.stencil[rows].contains(&bones.particle[g]) {
            Some("names the bone's own particle".to_owned())
        } else if padding
            .clone()
            .any(|k| bones.stencil[k] != NO_PARTICLE || bones.stencil_rest[k] != [0.0; 3])
        {
            Some("is not 0xFFFFFFFF and (0, 0, 0) past its count".to_owned())
        } else {
            None
        };
        if let Some(why) = why {
            return Err(refuse(
                name,
                ExportRule::BoneStencilMalformed,
                format!("the stencil of bone {g} (node {}) {why}", bones.node[g]),
            ));
        }
    }
    Ok(())
}

/// The garment bones of every cloth against the glTF, as golem's `check_bone_nodes` checks them and a little more:
/// each bone's node is a joint of its cloth's skin (its slot is written into [`GarmentBones::slot`]), no node is two
/// bones, no cloth's skin is over [`MAX_JOINTS_PER_SKIN`] joints, no pin, collider or vertex of the skin surface is
/// carried by a garment bone (the spec puts them on the body's joints; a cloth carried by the bones it drives would
/// follow itself a frame late), and no animation of the file keys a garment bone, which the cloth drives.
fn check_bone_nodes(
    gltf: &gltf::Gltf,
    cloths: &mut [FileCloth],
    surface: Option<&SkinSurface>,
) -> Result<(), ExportError> {
    // The cloth each bone node belongs to, and, per skin, which of its slots are garment bones (the node, or none).
    let mut owner: HashMap<u32, usize> = HashMap::new();
    let mut bone_slots: HashMap<usize, Vec<Option<u32>>> = HashMap::new();
    for (index, cloth) in cloths.iter_mut().enumerate() {
        let Some(skin) = gltf.document.skins().nth(cloth.skin) else {
            return Err(refuse(
                &cloth.name,
                ExportRule::ClothNamesNoSkin,
                format!("skin {} is not one of the file's skins", cloth.skin),
            ));
        };
        let joints: Vec<u32> = skin.joints().map(|j| j.index() as u32).collect();
        if joints.len() > MAX_JOINTS_PER_SKIN {
            return Err(refuse(
                &cloth.name,
                ExportRule::SkinOverJointLimit,
                format!(
                    "skin {} has {} joints, {} of them this cloth's garment bones, and Bevy draws a skinned mesh with at most {MAX_JOINTS_PER_SKIN}",
                    cloth.skin,
                    joints.len(),
                    cloth.bones.len()
                ),
            ));
        }
        let flags = bone_slots.entry(cloth.skin).or_insert_with(|| vec![None; joints.len()]);
        let mut slots = Vec::with_capacity(cloth.bones.len());
        for &node in &cloth.bones.node {
            let Some(slot) = joints.iter().position(|&j| j == node) else {
                return Err(refuse(
                    &cloth.name,
                    ExportRule::BoneNodeNotInSkin,
                    format!(
                        "bones.node names node {node}, which is not a joint of the cloth's skin {}",
                        cloth.skin
                    ),
                ));
            };
            if let Some(&first) = owner.get(&node) {
                return Err(refuse(
                    &cloth.name,
                    ExportRule::BoneNodeRepeated,
                    format!("node {node} is a bone of cloth {} already", first),
                ));
            }
            owner.insert(node, index);
            flags[slot] = Some(node);
            slots.push(slot as u32);
        }
        cloth.bones.slot = slots;
    }
    let on_bone = |name: &str, field: &str, skin: usize, joint: u16| -> Result<(), ExportError> {
        match bone_slots.get(&skin).and_then(|flags| flags.get(joint as usize)).copied().flatten() {
            Some(node) => Err(refuse(
                name,
                ExportRule::JointOutsideSkin,
                format!(
                    "{field} names joint {joint} of skin {skin}, which is garment bone node {node}: the cloth is carried \
                     by the body's joints, never by the bones it drives"
                ),
            )),
            None => Ok(()),
        }
    };
    for cloth in cloths.iter() {
        for (joints, weights) in cloth.pin_joints.iter().zip(&cloth.pin_weights) {
            for (&joint, &weight) in joints.iter().zip(weights) {
                if weight != 0.0 {
                    on_bone(&cloth.name, "particles.pinJoints", cloth.skin, joint)?;
                }
            }
        }
        for c in &cloth.capsules {
            on_bone(&cloth.name, "colliders.capsules.joint", cloth.skin, c.joint)?;
        }
        for s in &cloth.spheres {
            on_bone(&cloth.name, "colliders.spheres.joint", cloth.skin, s.joint)?;
        }
    }
    if let Some(surface) = surface {
        for (joints, weights) in surface.joints.iter().zip(&surface.weights) {
            for (&joint, &weight) in joints.iter().zip(weights) {
                if weight != 0.0 {
                    on_bone("surface", "surface.joints", surface.skin, joint)?;
                }
            }
        }
    }
    for (index, animation) in gltf.document.animations().enumerate() {
        for channel in animation.channels() {
            let target = channel.target();
            let node = target.node();
            if let Some(&cloth) = owner.get(&(node.index() as u32)) {
                return Err(refuse(
                    &cloths[cloth].name,
                    ExportRule::GarmentBoneKeyed,
                    format!(
                        "animation {:?} (#{index}) keys the {:?} of garment bone {:?} (node {}), which the cloth \
                         drives: a clip must leave the garment bones to the cloth",
                        animation.name().unwrap_or(""),
                        target.property(),
                        node.name().unwrap_or(""),
                        node.index()
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn read_cloth(
    gltf: &gltf::Gltf,
    json: &gltf::json::Value,
    position: usize,
    solver: Solver,
    file_has_surface: bool,
    skin_joints: &dyn Fn(usize) -> Option<usize>,
) -> Result<(FileCloth, usize, usize), ExportError> {
    let name = json.get("name").and_then(|v| v.as_str()).unwrap_or("(unnamed)");
    let as_usize = |key: &str| {
        json.get(key).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| {
            refuse(name, ExportRule::Malformed, format!("{key} is missing or not a non-negative integer"))
        })
    };
    let (node, layer, skin) = (as_usize("node")?, as_usize("layer")?, as_usize("skin")?);
    let reader = Reader { source: Blob { gltf }, json, name };

    // Required groups.
    let rest: Vec<[f32; 3]> = reader.rows("particles.rest")?;
    let inverse_mass: Vec<f32> = reader.scalars("particles.inverseMass")?;
    let pin_joints: Vec<[u16; 4]> = reader.rows("particles.pinJoints")?;
    let pin_weights: Vec<[f32; 4]> = reader.rows("particles.pinWeights")?;
    let triangles: Vec<[u32; 3]> = reader.rows("triangles")?;
    let distance_pairs: Vec<[u32; 2]> = reader.rows("constraints.distance.pairs")?;
    let distance_rest_m: Vec<f32> = reader.scalars("constraints.distance.restLength")?;
    let distance_compliance: Vec<f32> = reader.scalars("constraints.distance.compliance")?;
    let distance_colour_ends: Vec<u32> = reader.scalars("constraints.distance.colourEnds")?;
    let tether_particle: Vec<u32> = reader.scalars("constraints.tether.particle")?;
    let tether_anchor: Vec<u32> = reader.scalars("constraints.tether.anchor")?;
    let tether_length_m: Vec<f32> = reader.scalars("constraints.tether.maxLength")?;
    let binding = Binding {
        particle: reader.scalars("binding.particle")?,
        triangle: reader.scalars("binding.triangle")?,
        barycentric: reader.rows("binding.barycentric")?,
        offset: reader.scalars("binding.offset")?,
    };
    let bones = GarmentBones {
        node: reader.scalars("bones.node")?,
        slot: Vec::new(),
        particle: reader.scalars("bones.particle")?,
        stencil_count: reader.scalars("bones.stencilCount")?,
        stencil: reader.scalars("bones.stencil")?,
        stencil_rest: reader.rows("bones.stencilRest")?,
    };
    let settled: Option<Vec<[f32; 3]>> = reader.optional_rows("particles.settled")?;

    // Optional groups.
    let (mut bend_ids, mut bend_k, mut bend_rest_m, mut bend_compliance, mut bend_colour_ends) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    if group_present(
        &reader,
        &[
            "constraints.bend.ids",
            "constraints.bend.weights",
            "constraints.bend.restResidual",
            "constraints.bend.compliance",
            "constraints.bend.colourEnds",
        ],
    )? {
        bend_ids = reader.rows::<u32, 4>("constraints.bend.ids")?;
        bend_k = reader.rows::<f32, 4>("constraints.bend.weights")?;
        bend_rest_m = reader.rows::<f32, 3>("constraints.bend.restResidual")?;
        bend_compliance = reader.scalars::<f32>("constraints.bend.compliance")?;
        bend_colour_ends = reader.scalars::<u32>("constraints.bend.colourEnds")?;
    }
    let (mut max_distance_particle, mut max_distance_m) = (Vec::new(), Vec::new());
    if group_present(&reader, &["maxDistance.particle", "maxDistance.radius"])? {
        max_distance_particle = reader.scalars::<u32>("maxDistance.particle")?;
        max_distance_m = reader.scalars::<f32>("maxDistance.radius")?;
    }
    let mut backstop_particle = Vec::new();
    let mut backstop_offset_m = Vec::new();
    if group_present(&reader, &["backstop.particle", "backstop.offset"])? {
        backstop_particle = reader.scalars::<u32>("backstop.particle")?;
        backstop_offset_m = reader.scalars::<f32>("backstop.offset")?;
    }
    let mut backstop = None;
    if group_present(&reader, &["backstop.skin.row", "backstop.skin.standoff"])? {
        let surface_triangles = reader
            .json
            .get("backstop")
            .and_then(|b| b.get("skin"))
            .and_then(|s| s.get("surfaceTriangles"))
            .and_then(|n| n.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                refuse(name, ExportRule::SurfaceTrianglesInvalid, "backstop.skin.surfaceTriangles is missing")
            })?;
        backstop = Some(BackstopSkin {
            surface_triangles,
            rows: reader.scalars("backstop.skin.row")?,
            standoff: reader.scalars("backstop.skin.standoff")?,
        });
    }
    let mut sim_rows = Vec::new();
    if group_present(
        &reader,
        &[
            "backstop.sim.row",
            "backstop.sim.cloth",
            "backstop.sim.triangle",
            "backstop.sim.weights",
            "backstop.sim.standoff",
        ],
    )? {
        let row = reader.scalars::<u32>("backstop.sim.row")?;
        let cloth = reader.scalars::<u32>("backstop.sim.cloth")?;
        let triangle = reader.scalars::<u32>("backstop.sim.triangle")?;
        let weights = reader.rows::<f32, 3>("backstop.sim.weights")?;
        let standoff = reader.scalars::<f32>("backstop.sim.standoff")?;
        disagree(
            name,
            &[
                ("backstop.sim.row", row.len()),
                ("backstop.sim.cloth", cloth.len()),
                ("backstop.sim.triangle", triangle.len()),
                ("backstop.sim.weights", weights.len()),
                ("backstop.sim.standoff", standoff.len()),
            ],
        )?;
        for i in 0..row.len() {
            sim_rows.push(SimRow {
                row: row[i],
                cloth: cloth[i],
                triangle: triangle[i],
                weights: weights[i],
                standoff: standoff[i],
            });
        }
    }
    let mut capsules = Vec::new();
    let mut capsule_radius_a_m = Vec::new();
    let mut capsule_radius_b_m = Vec::new();
    if group_present(
        &reader,
        &[
            "colliders.capsules.joint",
            "colliders.capsules.a",
            "colliders.capsules.b",
            "colliders.capsules.radiusA",
            "colliders.capsules.radiusB",
        ],
    )? {
        let joint = reader.scalars::<u16>("colliders.capsules.joint")?;
        let a = reader.rows::<f32, 3>("colliders.capsules.a")?;
        let b = reader.rows::<f32, 3>("colliders.capsules.b")?;
        capsule_radius_a_m = reader.scalars::<f32>("colliders.capsules.radiusA")?;
        capsule_radius_b_m = reader.scalars::<f32>("colliders.capsules.radiusB")?;
        disagree(
            name,
            &[
                ("colliders.capsules.joint", joint.len()),
                ("colliders.capsules.a", a.len()),
                ("colliders.capsules.b", b.len()),
                ("colliders.capsules.radiusA", capsule_radius_a_m.len()),
                ("colliders.capsules.radiusB", capsule_radius_b_m.len()),
            ],
        )?;
        capsules = (0..joint.len()).map(|i| CapsuleSkin { joint: joint[i], a: a[i], b: b[i] }).collect();
    }
    let mut spheres = Vec::new();
    let mut sphere_radius_m = Vec::new();
    if group_present(
        &reader,
        &["colliders.spheres.joint", "colliders.spheres.centre", "colliders.spheres.radius"],
    )? {
        let joint = reader.scalars::<u16>("colliders.spheres.joint")?;
        let centre = reader.rows::<f32, 3>("colliders.spheres.centre")?;
        sphere_radius_m = reader.scalars::<f32>("colliders.spheres.radius")?;
        disagree(
            name,
            &[
                ("colliders.spheres.joint", joint.len()),
                ("colliders.spheres.centre", centre.len()),
                ("colliders.spheres.radius", sphere_radius_m.len()),
            ],
        )?;
        spheres = (0..joint.len()).map(|i| SphereSkin { joint: joint[i], centre: centre[i] }).collect();
    }

    let (mut ceiling_particle, mut ceiling_standoff_m, mut ceiling) = (Vec::new(), Vec::new(), None);
    if group_present(
        &reader,
        &[
            "ceiling.particle",
            "ceiling.standoff",
            "ceiling.surface.position",
            "ceiling.surface.joints",
            "ceiling.surface.weights",
            "ceiling.surface.triangles",
        ],
    )? {
        ceiling_particle = reader.scalars::<u32>("ceiling.particle")?;
        ceiling_standoff_m = reader.scalars::<f32>("ceiling.standoff")?;
        let surface = CeilingSurface {
            position: reader.rows("ceiling.surface.position")?,
            joints: reader.rows("ceiling.surface.joints")?,
            weights: reader.rows("ceiling.surface.weights")?,
            triangles: reader.rows("ceiling.surface.triangles")?,
        };
        disagree(
            name,
            &[("ceiling.particle", ceiling_particle.len()), ("ceiling.standoff", ceiling_standoff_m.len())],
        )?;
        disagree(
            name,
            &[
                ("ceiling.surface.position", surface.position.len()),
                ("ceiling.surface.joints", surface.joints.len()),
                ("ceiling.surface.weights", surface.weights.len()),
            ],
        )?;
        ceiling = Some(surface);
    }

    // The checks of the writer's `check_cloths`, in its order.
    if let Some(count) = json.get("particles").and_then(|p| p.get("count")).and_then(|c| c.as_u64())
        && count as usize != rest.len()
    {
        return Err(refuse(
            name,
            ExportRule::RowsDisagree,
            "particles.count differs from the rows of particles.rest",
        ));
    }
    let n = rest.len();
    for (field, values) in [
        ("particles.rest", flat3(&rest).collect::<Vec<_>>()),
        ("particles.inverseMass", inverse_mass.clone()),
        ("particles.pinWeights", flat4(&pin_weights).collect()),
        ("constraints.distance.restLength", distance_rest_m.clone()),
        ("constraints.distance.compliance", distance_compliance.clone()),
        ("constraints.tether.maxLength", tether_length_m.clone()),
        ("binding.barycentric", flat3(&binding.barycentric).collect()),
        ("binding.offset", binding.offset.clone()),
        ("constraints.bend.weights", flat4(&bend_k).collect()),
        ("constraints.bend.restResidual", flat3(&bend_rest_m).collect()),
        ("constraints.bend.compliance", bend_compliance.clone()),
        ("maxDistance.radius", max_distance_m.clone()),
        ("backstop.offset", backstop_offset_m.clone()),
        ("colliders.capsules.radiusA", capsule_radius_a_m.clone()),
        ("colliders.capsules.radiusB", capsule_radius_b_m.clone()),
        ("colliders.spheres.radius", sphere_radius_m.clone()),
        ("ceiling.standoff", ceiling_standoff_m.clone()),
    ] {
        finite(name, field, values)?;
    }
    if let Some(s) = &settled {
        finite(name, "particles.settled", flat3(s))?;
    }
    if let Some(b) = &backstop {
        finite(name, "backstop.skin.standoff", b.standoff.iter().copied())?;
    }
    for r in &sim_rows {
        finite(name, "backstop.sim", r.weights.into_iter().chain([r.standoff]))?;
    }
    for c in &capsules {
        finite(name, "colliders.capsules", c.a.into_iter().chain(c.b))?;
    }
    for s in &spheres {
        finite(name, "colliders.spheres.centre", s.centre)?;
    }
    if let Some(c) = &ceiling {
        finite(name, "ceiling.surface.position", flat3(&c.position))?;
        finite(name, "ceiling.surface.weights", flat4(&c.weights))?;
    }
    disagree(
        name,
        &[
            ("particles.rest", n),
            ("particles.inverseMass", inverse_mass.len()),
            ("particles.pinJoints", pin_joints.len()),
            ("particles.pinWeights", pin_weights.len()),
        ],
    )?;
    if settled.as_ref().is_some_and(|s| s.len() != n) {
        return Err(refuse(
            name,
            ExportRule::RowsDisagree,
            "particles.settled differs in length from particles.rest",
        ));
    }
    disagree(
        name,
        &[
            ("constraints.distance.pairs", distance_pairs.len()),
            ("constraints.distance.restLength", distance_rest_m.len()),
            ("constraints.distance.compliance", distance_compliance.len()),
        ],
    )?;
    disagree(
        name,
        &[
            ("constraints.tether.particle", tether_particle.len()),
            ("constraints.tether.anchor", tether_anchor.len()),
            ("constraints.tether.maxLength", tether_length_m.len()),
        ],
    )?;
    disagree(
        name,
        &[
            ("binding.particle", binding.particle.len()),
            ("binding.triangle", binding.triangle.len()),
            ("binding.barycentric", binding.barycentric.len()),
            ("binding.offset", binding.offset.len()),
        ],
    )?;
    disagree(
        name,
        &[
            ("constraints.bend.ids", bend_ids.len()),
            ("constraints.bend.weights", bend_k.len()),
            ("constraints.bend.restResidual", bend_rest_m.len()),
            ("constraints.bend.compliance", bend_compliance.len()),
        ],
    )?;
    disagree(
        name,
        &[
            ("maxDistance.particle", max_distance_particle.len()),
            ("maxDistance.radius", max_distance_m.len()),
        ],
    )?;
    if let Some(b) = &backstop {
        disagree(name, &[("backstop.skin.row", b.rows.len()), ("backstop.skin.standoff", b.standoff.len())])?;
    }
    disagree(
        name,
        &[("backstop.particle", backstop_particle.len()), ("backstop.offset", backstop_offset_m.len())],
    )?;
    if n > MAX_PARTICLES_PER_CLOTH {
        return Err(refuse(
            name,
            ExportRule::TooManyParticles,
            format!("{n} particles, at most {MAX_PARTICLES_PER_CLOTH}"),
        ));
    }
    let distance = distance_pairs.len();
    if distance > MAX_DISTANCE_CONSTRAINTS_PER_CLOTH {
        return Err(refuse(
            name,
            ExportRule::TooManyDistanceConstraints,
            format!("{distance} distance constraints, at most {MAX_DISTANCE_CONSTRAINTS_PER_CLOTH}"),
        ));
    }
    let stencils = bend_ids.len();
    if stencils > MAX_BEND_STENCILS_PER_CLOTH {
        return Err(refuse(
            name,
            ExportRule::TooManyBendStencils,
            format!("{stencils} bend stencils, at most {MAX_BEND_STENCILS_PER_CLOTH}"),
        ));
    }
    if capsules.len() > MAX_CAPSULES_PER_CLOTH {
        return Err(refuse(
            name,
            ExportRule::TooManyCapsules,
            format!("{} capsules, at most {MAX_CAPSULES_PER_CLOTH}", capsules.len()),
        ));
    }
    // A tapered capsule is the cone tangent to its end spheres; where one holds the other there is none. Read in `f64`
    // from the file's `f32`, as the writer checks the values it writes; the radii and ends are finite (checked above).
    for (c, capsule) in capsules.iter().enumerate() {
        let length = (0..3).map(|k| (capsule.b[k] as f64 - capsule.a[k] as f64).powi(2)).sum::<f64>().sqrt();
        let dr = (capsule_radius_a_m[c] as f64 - capsule_radius_b_m[c] as f64).abs();
        if dr >= length {
            return Err(refuse(
                name,
                ExportRule::CapsuleEndInsideOther,
                format!(
                    "capsule {c}'s radii differ by {dr} m, its length is {length} m: one end sphere holds the other"
                ),
            ));
        }
    }
    if inverse_mass.iter().any(|&w| w < 0.0) {
        return Err(refuse(name, ExportRule::NegativeInverseMass, "an inverse mass is below 0"));
    }
    if distance_rest_m.iter().any(|&l| l < 0.0) {
        return Err(refuse(
            name,
            ExportRule::NegativeRestLength,
            "constraints.distance.restLength holds a negative length",
        ));
    }
    let Some(joints) = skin_joints(skin) else {
        return Err(refuse(
            name,
            ExportRule::ClothNamesNoSkin,
            format!("skin {skin} is not one of the file's skins"),
        ));
    };
    joints_in(name, "particles.pinJoints", skin, pin_joints.iter().flatten().copied(), joints)?;
    joints_in(name, "colliders.capsules.joint", skin, capsules.iter().map(|c| c.joint), joints)?;
    joints_in(name, "colliders.spheres.joint", skin, spheres.iter().map(|s| s.joint), joints)?;
    if let Some(c) = &ceiling {
        joints_in(name, "ceiling.surface.joints", skin, c.joints.iter().flatten().copied(), joints)?;
    }
    index_in(name, "constraints.distance.pairs", distance_pairs.iter().flatten().copied(), n, false)?;
    index_in(name, "constraints.bend.ids", bend_ids.iter().flatten().copied(), n, false)?;
    index_in(name, "constraints.tether.particle", tether_particle.iter().copied(), n, false)?;
    index_in(name, "constraints.tether.anchor", tether_anchor.iter().copied(), n, false)?;
    index_in(name, "maxDistance.particle", max_distance_particle.iter().copied(), n, false)?;
    index_in(name, "backstop.particle", backstop_particle.iter().copied(), n, false)?;
    index_in(name, "triangles", triangles.iter().flatten().copied(), n, false)?;
    index_in(name, "binding.particle", binding.particle.iter().copied(), n, true)?;
    index_in(name, "binding.triangle", binding.triangle.iter().copied(), triangles.len(), true)?;
    disagree(
        name,
        &[
            ("bones.node", bones.node.len()),
            ("bones.particle", bones.particle.len()),
            ("bones.stencilCount", bones.stencil_count.len()),
        ],
    )?;
    disagree(
        name,
        &[("bones.stencil", bones.stencil.len()), ("bones.stencilRest", bones.stencil_rest.len())],
    )?;
    finite(name, "bones.stencilRest", flat3(&bones.stencil_rest))?;
    check_stencils(name, &bones, n)?;
    colour_ends(name, "constraints.distance.colourEnds", &distance_colour_ends, distance)?;
    if !bend_colour_ends.is_empty() || stencils > 0 {
        colour_ends(name, "constraints.bend.colourEnds", &bend_colour_ends, stencils)?;
    }
    let free = inverse_mass.iter().filter(|&&w| w > 0.0).count();
    if tether_particle.len() != free {
        return Err(refuse(
            name,
            ExportRule::RowsNotOnePerFreeParticle,
            format!("{} tethers for {free} free particles", tether_particle.len()),
        ));
    }
    for (field, rows) in
        [("maxDistance.particle", &max_distance_particle), ("backstop.particle", &backstop_particle)]
    {
        if !rows.is_empty() && rows.len() != free {
            return Err(refuse(
                name,
                ExportRule::RowsNotOnePerFreeParticle,
                format!("{field} has {} rows for {free} free particles", rows.len()),
            ));
        }
    }
    let rows = backstop_particle.len();
    if rows == 0 && (backstop.is_some() || !sim_rows.is_empty()) {
        return Err(refuse(
            name,
            ExportRule::MissingAccessor,
            "backstop rows name a backstop the cloth does not have",
        ));
    }
    if let Some(b) = &backstop {
        index_in(name, "backstop.skin.row", b.rows.iter().copied(), rows, false)?;
        if b.standoff.iter().any(|&s| s < 0.0) {
            return Err(refuse(
                name,
                ExportRule::NegativeStandoff,
                "backstop.skin.standoff holds a negative length",
            ));
        }
    }
    index_in(name, "backstop.sim.row", sim_rows.iter().map(|r| r.row), rows, false)?;
    if rows > 0 {
        let mut named: Vec<u32> = backstop
            .iter()
            .flat_map(|b| b.rows.iter().copied())
            .chain(sim_rows.iter().map(|r| r.row))
            .collect();
        named.sort_unstable();
        let once = named.len() == rows && named.windows(2).all(|w| w[0] != w[1]);
        if !once {
            return Err(refuse(
                name,
                ExportRule::BackstopRowsNotPartitioned,
                format!(
                    "backstop.skin.row and backstop.sim.row must name each of the {rows} backstop rows once, they name {}",
                    named.len()
                ),
            ));
        }
    }
    if let Some(c) = &ceiling {
        check_ceiling(
            name,
            c,
            &ceiling_particle,
            &ceiling_standoff_m,
            &inverse_mass,
            rows,
            file_has_surface,
        )?;
    }
    if !sim_rows.is_empty() {
        if let Some(inner) = sim_rows.iter().map(|r| r.cloth).filter(|&c| c as usize >= position).max() {
            return Err(refuse(
                name,
                ExportRule::BackstopClothNotInner,
                format!("backstop.sim.cloth names {inner}, and this cloth is {position}"),
            ));
        }
        let mut below: Vec<u32> = sim_rows.iter().map(|r| r.cloth).collect();
        below.sort_unstable();
        below.dedup();
        if below.len() > MAX_LAYERS_BELOW_CLOTH {
            return Err(refuse(
                name,
                ExportRule::TooManyLayersBelow,
                format!("{} cloths below, at most {MAX_LAYERS_BELOW_CLOTH}", below.len()),
            ));
        }
    }

    let rig = RigArrays {
        name: name.to_owned(),
        damping_per_s: solver.damping_per_s,
        gravity_mps2: solver.gravity,
        rest,
        inverse_mass,
        distance_pairs,
        distance_rest_m,
        distance_compliance,
        distance_colour_ends,
        bend_ids,
        bend_k,
        bend_rest_m,
        bend_compliance,
        bend_colour_ends,
        tether_particle,
        tether_anchor,
        tether_length_m,
        max_distance_particle,
        max_distance_m,
        backstop_particle,
        backstop_offset_m,
        ceiling_particle,
        ceiling_standoff_m,
        capsule_radius_a_m,
        capsule_radius_b_m,
        sphere_radius_m,
    };
    let cloth = FileCloth {
        name: name.to_owned(),
        node,
        layer,
        skin,
        rig,
        settled,
        pin_joints,
        pin_weights,
        triangles,
        backstop,
        sim_rows,
        capsules,
        spheres,
        ceiling,
        binding,
        bones,
    };
    Ok((cloth, n, joints))
}

/// The writer's `_check_ceiling`, in its order: the rows on free particles with a backstop row, each once, their
/// standoffs 0 or more, the surface of a size a loader holds and its triangles over its vertices, and the file's skin
/// surface there to say how wide a pick's band is.
fn check_ceiling(
    name: &str,
    surface: &CeilingSurface,
    particle: &[u32],
    standoff: &[f32],
    inverse_mass: &[f32],
    backstop_rows: usize,
    file_has_surface: bool,
) -> Result<(), ExportError> {
    index_in(name, "ceiling.particle", particle.iter().copied(), inverse_mass.len(), false)?;
    let mut sorted = particle.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err(refuse(
            name,
            ExportRule::BackstopRowsNotPartitioned,
            "ceiling.particle names a particle twice",
        ));
    }
    if particle.iter().any(|&i| inverse_mass[i as usize] <= 0.0) {
        return Err(refuse(
            name,
            ExportRule::CeilingOnPinnedParticle,
            "ceiling.particle names a pinned particle",
        ));
    }
    if backstop_rows == 0 {
        return Err(refuse(
            name,
            ExportRule::CeilingWithoutBackstop,
            "a ceiling pinches against the backstop, and this cloth has none",
        ));
    }
    if standoff.iter().any(|&s| s < 0.0) {
        return Err(refuse(name, ExportRule::NegativeStandoff, "ceiling.standoff holds a negative length"));
    }
    let (vertices, triangles) = (surface.position.len(), surface.triangles.len());
    if vertices > MAX_SURFACE_VERTICES || triangles > MAX_SURFACE_TRIANGLES {
        return Err(refuse(
            name,
            ExportRule::SurfaceTooBig,
            format!(
                "the ceiling's surface has {vertices} vertices and {triangles} triangles, \
                 at most {MAX_SURFACE_VERTICES} and {MAX_SURFACE_TRIANGLES}"
            ),
        ));
    }
    index_in(
        name,
        "ceiling.surface.triangles",
        surface.triangles.iter().flatten().copied(),
        vertices,
        false,
    )?;
    if !file_has_surface {
        return Err(refuse(
            name,
            ExportRule::SurfaceMissing,
            "the ceiling's rows pick with the skin surface's pickBand and vertexNormalAreaMin, and the file holds none",
        ));
    }
    Ok(())
}

/// The file's skin surface: its arrays agree, are finite, in range and of a size a loader holds.
fn read_surface(
    gltf: &gltf::Gltf,
    json: &gltf::json::Value,
    skin_joints: &dyn Fn(usize) -> Option<usize>,
) -> Result<SkinSurface, ExportError> {
    const NAME: &str = "surface";
    let malformed = |detail: String| refuse(NAME, ExportRule::Malformed, detail);
    let skin = json
        .get("skin")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| malformed("surface.skin is missing or not a non-negative integer".into()))?;
    let constant = |key: &str| {
        let value = json.get(key).and_then(|v| v.as_f64()).ok_or_else(|| {
            refuse(
                NAME,
                ExportRule::SurfaceConstantInvalid,
                format!("surface.{key} is missing or not a number"),
            )
        })? as f32;
        if value.is_finite() && value > 0.0 {
            Ok(value)
        } else {
            Err(refuse(
                NAME,
                ExportRule::SurfaceConstantInvalid,
                format!("surface.{key} is {value}, not a positive number"),
            ))
        }
    };
    let (pick_band, normal_area_min) = (constant("pickBand")?, constant("vertexNormalAreaMin")?);
    let reader = Reader { source: Blob { gltf }, json, name: NAME };
    let position: Vec<[f32; 3]> = reader.rows("position")?;
    let joints: Vec<[u16; 4]> = reader.rows("joints")?;
    let weights: Vec<[f32; 4]> = reader.rows("weights")?;
    let triangles: Vec<[u32; 3]> = reader.rows("triangles")?;
    disagree(
        NAME,
        &[
            ("surface.position", position.len()),
            ("surface.joints", joints.len()),
            ("surface.weights", weights.len()),
        ],
    )?;
    if position.is_empty() || triangles.is_empty() {
        return Err(refuse(NAME, ExportRule::MissingAccessor, "the surface has no vertices or no triangles"));
    }
    if position.len() > MAX_SURFACE_VERTICES || triangles.len() > MAX_SURFACE_TRIANGLES {
        return Err(refuse(
            NAME,
            ExportRule::SurfaceTooBig,
            format!(
                "{} vertices and {} triangles, at most {MAX_SURFACE_VERTICES} and {MAX_SURFACE_TRIANGLES}",
                position.len(),
                triangles.len()
            ),
        ));
    }
    finite(NAME, "surface.position", flat3(&position))?;
    finite(NAME, "surface.weights", flat4(&weights))?;
    index_in(NAME, "surface.triangles", triangles.iter().flatten().copied(), position.len(), false)?;
    let Some(count) = skin_joints(skin) else {
        return Err(refuse(
            NAME,
            ExportRule::ClothNamesNoSkin,
            format!("skin {skin} is not one of the file's skins"),
        ));
    };
    joints_in(NAME, "surface.joints", skin, joints.iter().flatten().copied(), count)?;
    Ok(SkinSurface { skin, pick_band, normal_area_min, position, joints, weights, triangles })
}

/// Reads the extension from a loaded glTF: `Ok(None)` if the file does not carry it, the cloths if it does, and
/// the first rule it breaks if it is malformed. The GLB's BIN chunk must hold every accessor.
pub fn read(gltf: &gltf::Gltf) -> Result<Option<ClothFile>, ExportError> {
    let Some(body) = gltf.extension_value(EXTENSION) else { return Ok(None) };
    if gltf.document.extensions_required().any(|name| name == EXTENSION) {
        return Err(refuse(
            "file",
            ExportRule::ExtensionRequiredNotUsed,
            format!("{EXTENSION} is in extensionsRequired; it is only ever used"),
        ));
    }
    let version = body.get("specVersion").and_then(|v| v.as_str());
    if let Some(old) = version.filter(|v| SUPERSEDED_SPEC_VERSIONS.contains(v)) {
        return Err(refuse(
            "file",
            ExportRule::SpecVersionSuperseded,
            format!(
                "specVersion {old:?} is an earlier golem's, this reads {SPEC_VERSION:?}: re-dress to upgrade \
                 (dress_character writes the garment bones the game drives from the cloth)"
            ),
        ));
    }
    if version != Some(SPEC_VERSION) {
        return Err(refuse(
            "file",
            ExportRule::UnknownSpecVersion,
            format!("specVersion {version:?}, this reads {SPEC_VERSION:?}"),
        ));
    }
    let malformed = |detail: &str| refuse("file", ExportRule::Malformed, detail.to_owned());
    let step = body.get("solver").ok_or_else(|| malformed("solver is missing"))?;
    let number = |key: &str| {
        step.get(key)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| malformed(&format!("solver.{key} is missing or not a number")))
    };
    let (hz, per_frame, iterations) =
        (number("substepHz")?, number("substepsPerFrame")?, number("iterationsPerSubstep")?);
    if (hz, per_frame, iterations)
        != (SUBSTEP_HZ as f64, SUBSTEPS_PER_FRAME as f64, ITERATIONS_PER_SUBSTEP as f64)
    {
        return Err(refuse(
            "file",
            ExportRule::SolverIsNotTheReferenceStep,
            format!(
                "{step}: the reference steps {SUBSTEPS_PER_FRAME} substeps at {SUBSTEP_HZ} Hz, one pass each"
            ),
        ));
    }
    let gravity = step
        .get("gravity")
        .and_then(|g| g.as_array())
        .filter(|g| g.len() == 3)
        .and_then(|g| Some([g[0].as_f64()? as f32, g[1].as_f64()? as f32, g[2].as_f64()? as f32]))
        .ok_or_else(|| malformed("solver.gravity is not three numbers"))?;
    let damping_per_s = number("dampingPerS")? as f32;
    if !(gravity.iter().all(|g| g.is_finite()) && damping_per_s.is_finite()) {
        return Err(refuse(
            "file",
            ExportRule::NonFinite,
            "the solver's gravity or damping is not a finite number",
        ));
    }
    let solver = Solver { gravity, damping_per_s };
    let entries = body
        .get("cloths")
        .and_then(|c| c.as_array())
        .ok_or_else(|| malformed("cloths is missing or not a list"))?;
    if entries.len() > MAX_CLOTHS_PER_FILE {
        return Err(refuse(
            "file",
            ExportRule::TooManyCloths,
            format!("{} cloths, at most {MAX_CLOTHS_PER_FILE}", entries.len()),
        ));
    }
    let skin_joint_counts = |skin: usize| gltf.document.skins().nth(skin).map(|s| s.joints().count());
    let surface = body.get("surface").map(|json| read_surface(gltf, json, &skin_joint_counts)).transpose()?;
    let mut cloths = Vec::with_capacity(entries.len());
    let mut particles = 0;
    for (position, entry) in entries.iter().enumerate() {
        let (cloth, n, _) = read_cloth(gltf, entry, position, solver, surface.is_some(), &skin_joint_counts)?;
        particles += n;
        cloths.push(cloth);
    }
    if particles > MAX_PARTICLES_PER_CHARACTER {
        return Err(refuse(
            "file",
            ExportRule::TooManyParticlesInCharacter,
            format!(
                "{particles} particles over {} cloths, at most {MAX_PARTICLES_PER_CHARACTER}",
                cloths.len()
            ),
        ));
    }
    // The skin rows read one surface: there must be one, on the skin they are on, and something must read it.
    let readers: Vec<&FileCloth> = cloths.iter().filter(|c| c.backstop.is_some()).collect();
    match &surface {
        None => {
            if let Some(cloth) = readers.first() {
                return Err(refuse(
                    &cloth.name,
                    ExportRule::SurfaceMissing,
                    "backstop.skin rows read a skin surface the file does not hold",
                ));
            }
        }
        Some(surface) => {
            if readers.is_empty() {
                return Err(refuse(
                    "surface",
                    ExportRule::SurfaceNotReadByAnyCloth,
                    "the file holds a skin surface and no cloth reads it",
                ));
            }
            for cloth in &readers {
                let reads = cloth.backstop.as_ref().map_or(0, |b| b.surface_triangles as usize);
                if reads == 0 || reads > surface.triangles.len() {
                    return Err(refuse(
                        &cloth.name,
                        ExportRule::SurfaceTrianglesInvalid,
                        format!(
                            "backstop.skin.surfaceTriangles is {reads}; the surface has {} and a cloth reads the first of them, at least one",
                            surface.triangles.len()
                        ),
                    ));
                }
            }
            if let Some(cloth) = readers.iter().find(|c| c.skin != surface.skin) {
                return Err(refuse(
                    &cloth.name,
                    ExportRule::SurfaceSkinDiffers,
                    format!(
                        "the cloth is on skin {} and the file's skin surface on skin {}",
                        cloth.skin, surface.skin
                    ),
                ));
            }
        }
    }
    // A backstop row reads a triangle of a cloth below: it must be one the cloth has.
    for cloth in &cloths {
        for row in &cloth.sim_rows {
            let below = &cloths[row.cloth as usize];
            if row.triangle as usize >= below.triangles.len() {
                return Err(refuse(
                    &cloth.name,
                    ExportRule::IndexOutsideItsArray,
                    format!(
                        "backstop.sim.triangle names {}, and cloth {} has {} triangles",
                        row.triangle,
                        row.cloth,
                        below.triangles.len()
                    ),
                ));
            }
        }
    }
    check_bone_nodes(gltf, &mut cloths, surface.as_ref())?;
    for cloth in &cloths {
        check_garment(gltf, cloth)?;
        check_unit_scale(gltf, cloth.skin, &cloth.name)?;
    }
    Ok(Some(ClothFile { solver, surface, cloths }))
}

/// The cloth's node must be a mesh of one primitive, skinned by the cloth's skin, with a binding row for each of its
/// vertices.
fn check_garment(gltf: &gltf::Gltf, cloth: &FileCloth) -> Result<(), ExportError> {
    let mismatch = |detail: String| refuse(&cloth.name, ExportRule::GarmentMismatch, detail);
    let Some(node) = gltf.document.nodes().nth(cloth.node) else {
        return Err(mismatch(format!("node {} is not one of the file's nodes", cloth.node)));
    };
    let Some(mesh) = node.mesh() else {
        return Err(mismatch(format!("node {} has no mesh", cloth.node)));
    };
    if mesh.primitives().count() != 1 {
        return Err(mismatch(format!(
            "node {}'s mesh has {} primitives, a garment has 1",
            cloth.node,
            mesh.primitives().count()
        )));
    }
    if node.skin().map(|s| s.index()) != Some(cloth.skin) {
        return Err(mismatch(format!(
            "node {} is skinned by {:?}, the cloth names skin {}",
            cloth.node,
            node.skin().map(|s| s.index()),
            cloth.skin
        )));
    }
    let vertices =
        mesh.primitives().next().and_then(|p| p.get(&gltf::Semantic::Positions)).map(|a| a.count());
    if vertices != Some(cloth.binding.particle.len()) {
        return Err(mismatch(format!(
            "the mesh has {vertices:?} vertices, the binding has {} rows",
            cloth.binding.particle.len()
        )));
    }
    Ok(())
}

type Mat4 = [[f32; 4]; 4];

const IDENTITY: Mat4 =
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0_f32; 4]; 4];
    for (c, column) in out.iter_mut().enumerate() {
        for (r, cell) in column.iter_mut().enumerate() {
            *cell = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

/// The skin's inverse bind matrices as columns, one per joint (the identity where the skin gives none).
pub fn inverse_binds(gltf: &gltf::Gltf, skin: usize, cloth: &str) -> Result<Vec<Mat4>, ExportError> {
    let Some(described) = gltf.document.skins().nth(skin) else {
        return Err(refuse(
            cloth,
            ExportRule::ClothNamesNoSkin,
            format!("skin {skin} is not one of the file's skins"),
        ));
    };
    let joints = described.joints().count();
    match described.inverse_bind_matrices() {
        None => Ok(vec![IDENTITY; joints]),
        Some(accessor) => Blob { gltf }.matrices(cloth, accessor.index()),
    }
}

impl Blob<'_> {
    fn matrices(&self, cloth: &str, index: usize) -> Result<Vec<Mat4>, ExportError> {
        let Some(accessor) = self.gltf.document.accessors().nth(index) else {
            return Err(refuse(
                cloth,
                ExportRule::MissingAccessor,
                format!("inverseBindMatrices: accessor {index} does not exist"),
            ));
        };
        if accessor.data_type() != DataType::F32 || accessor.dimensions() != Dimensions::Mat4 {
            return Err(refuse(
                cloth,
                ExportRule::AccessorTypeMismatch,
                format!("inverseBindMatrices: accessor {index} is not MAT4 of F32"),
            ));
        }
        let Some(view) = accessor.view() else {
            return Err(refuse(
                cloth,
                ExportRule::AccessorIsSparseOrStrided,
                "inverseBindMatrices has no buffer view",
            ));
        };
        let (Source::Bin, Some(blob)) = (view.buffer().source(), self.gltf.blob.as_deref()) else {
            return Err(refuse(
                cloth,
                ExportRule::AccessorNotInTheGlbChunk,
                "inverseBindMatrices is not in the GLB's BIN chunk",
            ));
        };
        let start = view.offset() + accessor.offset();
        let need = accessor.count() * 64;
        if start + need > blob.len() || view.stride().is_some() {
            return Err(refuse(
                cloth,
                ExportRule::AccessorNotInTheGlbChunk,
                "inverseBindMatrices runs past the BIN chunk or is strided",
            ));
        }
        Ok(blob[start..start + need]
            .as_chunks::<64>()
            .0
            .iter()
            .map(|m| core::array::from_fn(|c| core::array::from_fn(|r| f32::from_le(&m[(c * 4 + r) * 4..]))))
            .collect())
    }
}

fn local_matrix(node: &gltf::Node<'_>) -> Mat4 {
    node.transform().matrix()
}

/// The world matrix of a node from the local matrices of itself and its ancestors.
fn world_of(gltf: &gltf::Gltf, parents: &[Option<usize>], index: usize) -> Mat4 {
    let nodes: Vec<gltf::Node<'_>> = gltf.document.nodes().collect();
    let mut matrix = local_matrix(&nodes[index]);
    let mut at = index;
    while let Some(parent) = parents[at] {
        matrix = mat_mul(&local_matrix(&nodes[parent]), &matrix);
        at = parent;
    }
    matrix
}

/// Refuses a skin whose skinning matrices (`world(joint) * inverseBind`) carry a scale, by name. A column that is
/// not 1 long to [`SCALE_TOL`] is a scale; the writer holds the singular values to the same tolerance.
fn check_unit_scale(gltf: &gltf::Gltf, skin: usize, cloth: &str) -> Result<(), ExportError> {
    let nodes: Vec<gltf::Node<'_>> = gltf.document.nodes().collect();
    let mut parents = vec![None; nodes.len()];
    for node in &nodes {
        for child in node.children() {
            parents[child.index()] = Some(node.index());
        }
    }
    let inverse = inverse_binds(gltf, skin, cloth)?;
    let Some(described) = gltf.document.skins().nth(skin) else { return Ok(()) };
    for (slot, joint) in described.joints().enumerate() {
        let skinning = mat_mul(&world_of(gltf, &parents, joint.index()), &inverse[slot]);
        let scales: [f32; 3] = core::array::from_fn(|c| {
            let col = skinning[c];
            ((col[0] * col[0] + col[1] * col[1]) + col[2] * col[2]).sqrt()
        });
        if scales.iter().any(|s| (s - 1.0).abs() > SCALE_TOL) {
            return Err(refuse(
                cloth,
                ExportRule::SkinningMatrixNotUnitScale,
                format!(
                    "joint node {} ({:?}) of skin {skin} skins with column lengths {scales:?}, not 1 within {SCALE_TOL}",
                    joint.index(),
                    joint.name().unwrap_or("")
                ),
            ));
        }
    }
    Ok(())
}
