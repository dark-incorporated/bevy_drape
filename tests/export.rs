//! The reader refuses what the writer's own reader refuses, by the same rule names. Each case takes a fixture that
//! `golem_mcp` wrote, breaks it in one way (a JSON edit, or a patch of the BIN chunk), and expects that rule.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::gltf::gltf::Gltf;
use bevy_drape::export::{self, ExportRule};
use common::*;
use serde_json::{Value, json};

fn read_bytes(bytes: &[u8]) -> Result<Option<export::ClothFile>, export::ExportError> {
    export::read(&Gltf::from_slice_without_validation(bytes).unwrap())
}

/// A fixture with `edit` applied to its JSON and BIN chunk, given the accessor index of `path` in cloth `cloth`.
fn broken(
    name: &str,
    cloth_index: usize,
    path: &str,
    edit: impl FnOnce(&mut Value, &mut Vec<u8>, usize),
) -> Vec<u8> {
    broken_bytes(&std::fs::read(fixtures().join(name)).unwrap(), cloth_index, path, edit)
}

/// [`broken`] on a file's bytes.
fn broken_bytes(
    bytes: &[u8],
    cloth_index: usize,
    path: &str,
    edit: impl FnOnce(&mut Value, &mut Vec<u8>, usize),
) -> Vec<u8> {
    let (mut json, mut bin) = glb_parts(bytes);
    let mut node = &json["extensions"]["DARKINC_xpbd_cloth"]["cloths"][cloth_index];
    for key in path.split('.') {
        node = &node[key];
    }
    let accessor = node.as_u64().unwrap_or_else(|| panic!("{path} is not an accessor")) as usize;
    edit(&mut json, &mut bin, accessor);
    glb_join(&json, &bin)
}

fn refusal(bytes: &[u8]) -> (ExportRule, String) {
    match read_bytes(bytes) {
        Err(e) => (e.rule, e.to_string()),
        Ok(_) => (ExportRule::Malformed, "READ WITHOUT REFUSAL".to_owned()),
    }
}

fn put_f32(bin: &mut [u8], at: usize, value: f32) {
    bin[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bin: &mut [u8], at: usize, value: u32) {
    bin[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

#[test]
fn the_fixtures_read_as_golem_wrote_them() {
    let cape = read_bytes(&std::fs::read(fixtures().join("cape.glb")).unwrap()).unwrap().unwrap();
    assert_eq!(cape.cloths.len(), 1);
    let c = &cape.cloths[0];
    assert_eq!((c.name.as_str(), c.rig.rest.len(), c.triangles.len().min(1)), ("garment_0_cape", 317, 1));
    // The garment bones: one cloth skin, the body's 22 joints and then the cape's 79 bones, in the order of
    // `bones.node`.
    assert_eq!(c.bones.len(), 79);
    assert_eq!(c.bones.slot, (22..22 + 79).collect::<Vec<u32>>());
    assert!(c.bones.stencil_count.iter().all(|&k| (2..=24).contains(&k)));
    assert_eq!(c.rig.gravity_mps2, [0.0, -5.3954997, 0.0]);
    assert_eq!(c.rig.damping_per_s, 2.0);
    assert!(c.settled.is_some() && c.backstop.is_some());
    assert!(c.sim_rows.is_empty());
    let both = read_bytes(&std::fs::read(fixtures().join("skirt_cape.glb")).unwrap()).unwrap().unwrap();
    assert_eq!(both.cloths.iter().map(|c| c.rig.rest.len()).collect::<Vec<_>>(), [392, 204]);
    assert_eq!(both.cloths[1].sim_rows.len(), 23, "the cape reads 23 rows of the skirt");
    assert!(both.cloths[1].sim_rows.iter().all(|r| r.cloth == 0));
}

#[test]
fn a_glb_without_the_extension_is_not_an_error() {
    let bytes = tampered("cape.glb", |json| {
        json["extensions"].as_object_mut().unwrap().remove("DARKINC_xpbd_cloth");
    });
    assert!(read_bytes(&bytes).unwrap().is_none());
}

#[test]
fn every_file_level_rule_has_its_writers_name() {
    let cases: Vec<(ExportRule, &str, Vec<u8>)> = vec![
        (
            ExportRule::UnknownSpecVersion,
            "unknown_spec_version",
            tampered("cape.glb", |j| j["extensions"]["DARKINC_xpbd_cloth"]["specVersion"] = json!("5.0")),
        ),
        (
            ExportRule::SpecVersionSuperseded,
            "spec_version_superseded",
            tampered("cape.glb", |j| j["extensions"]["DARKINC_xpbd_cloth"]["specVersion"] = json!("3.0")),
        ),
        (
            ExportRule::SpecVersionSuperseded,
            "spec_version_superseded",
            tampered("cape.glb", |j| j["extensions"]["DARKINC_xpbd_cloth"]["specVersion"] = json!("4.1")),
        ),
        (
            ExportRule::SpecVersionSuperseded,
            "spec_version_superseded",
            tampered("cape.glb", |j| j["extensions"]["DARKINC_xpbd_cloth"]["specVersion"] = json!("1.0")),
        ),
        (
            ExportRule::SolverIsNotTheReferenceStep,
            "solver_is_not_the_reference_step",
            tampered("cape.glb", |j| {
                j["extensions"]["DARKINC_xpbd_cloth"]["solver"]["substepHz"] = json!(240)
            }),
        ),
        (
            ExportRule::SolverIsNotTheReferenceStep,
            "solver_is_not_the_reference_step",
            tampered("cape.glb", |j| {
                j["extensions"]["DARKINC_xpbd_cloth"]["solver"]["iterationsPerSubstep"] = json!(2)
            }),
        ),
        (
            ExportRule::ExtensionRequiredNotUsed,
            "extension_required_not_used",
            tampered("cape.glb", |j| j["extensionsRequired"] = json!(["DARKINC_xpbd_cloth"])),
        ),
        (
            ExportRule::TooManyCloths,
            "too_many_cloths",
            tampered("cape.glb", |j| {
                let first = cloth(j).clone();
                j["extensions"]["DARKINC_xpbd_cloth"]["cloths"] = Value::Array(vec![first; 9]);
            }),
        ),
        (
            ExportRule::ClothNamesNoSkin,
            "cloth_names_no_skin",
            tampered("cape.glb", |j| cloth(j)["skin"] = json!(7)),
        ),
        (
            ExportRule::SurfaceMissing,
            "backstop_surface_missing",
            tampered("cape.glb", |j| {
                j["extensions"]["DARKINC_xpbd_cloth"].as_object_mut().unwrap().remove("surface");
            }),
        ),
        (
            ExportRule::SurfaceNotReadByAnyCloth,
            "surface_not_read_by_any_cloth",
            tampered("cape.glb", |j| {
                cloth(j).as_object_mut().unwrap().remove("backstop");
            }),
        ),
        (
            ExportRule::SurfaceTrianglesInvalid,
            "surface_triangles_invalid",
            tampered("cape.glb", |j| cloth(j)["backstop"]["skin"]["surfaceTriangles"] = json!(0)),
        ),
        (
            ExportRule::SurfaceTrianglesInvalid,
            "surface_triangles_invalid",
            tampered("cape.glb", |j| cloth(j)["backstop"]["skin"]["surfaceTriangles"] = json!(u32::MAX)),
        ),
        (
            ExportRule::SurfaceConstantInvalid,
            "surface_constant_invalid",
            tampered("cape.glb", |j| {
                j["extensions"]["DARKINC_xpbd_cloth"]["surface"]["pickBand"] = json!(0.0)
            }),
        ),
        (
            ExportRule::NegativeStandoff,
            "negative_standoff",
            broken("cape.glb", 0, "backstop.skin.standoff", |j, bin, a| put_f32(bin, offset_of(j, a), -0.01)),
        ),
        (
            ExportRule::GarmentMismatch,
            "garment_does_not_match_cloth",
            tampered("cape.glb", |j| cloth(j)["node"] = json!(0)),
        ),
        (
            ExportRule::SkinningMatrixNotUnitScale,
            "skinning_matrix_not_unit_scale",
            tampered("cape.glb", |j| {
                let joint = j["skins"][0]["joints"][3].as_u64().unwrap() as usize;
                j["nodes"][joint]["scale"] = json!([1.02, 1.0, 1.0]);
            }),
        ),
    ];
    for (rule, name, bytes) in cases {
        let (got, text) = refusal(&bytes);
        assert_eq!(got, rule, "{text}");
        assert_eq!(got.name(), name);
    }
}

#[test]
fn every_accessor_rule_has_its_writers_name() {
    let rest = "particles.rest";
    let cases: Vec<(ExportRule, Vec<u8>)> = vec![
        (
            ExportRule::MissingAccessor,
            broken("cape.glb", 0, "constraints.distance.compliance", |j, _, _| {
                cloth(j)["constraints"]["distance"].as_object_mut().unwrap().remove("compliance");
            }),
        ),
        (
            ExportRule::MissingAccessor,
            tampered("cape.glb", |j| {
                j["extensions"]["DARKINC_xpbd_cloth"]["surface"].as_object_mut().unwrap().remove("joints");
            }),
        ),
        (
            ExportRule::BackstopRowsNotPartitioned,
            broken("cape.glb", 0, "backstop.skin.row", |j, bin, a| put_u32(bin, offset_of(j, a), 1)),
        ),
        (
            ExportRule::MissingAccessor,
            broken("cape.glb", 0, rest, |j, _, _| cloth(j)["particles"]["rest"] = json!(9999)),
        ),
        (
            ExportRule::AccessorTypeMismatch,
            broken("cape.glb", 0, "particles.inverseMass", |j, _, a| {
                j["accessors"][a]["componentType"] = json!(5125)
            }),
        ),
        (
            ExportRule::AccessorTypeMismatch,
            broken("cape.glb", 0, rest, |j, _, a| j["accessors"][a]["type"] = json!("VEC4")),
        ),
        (
            ExportRule::AccessorIsSparseOrStrided,
            broken("cape.glb", 0, rest, |j, _, a| {
                let view = j["accessors"][a]["bufferView"].as_u64().unwrap() as usize;
                j["bufferViews"][view]["byteStride"] = json!(12);
            }),
        ),
        (
            ExportRule::AccessorIsSparseOrStrided,
            broken("cape.glb", 0, rest, |j, _, a| {
                j["accessors"][a]["sparse"] = json!({"count": 1, "indices": {"bufferView": 0, "componentType": 5125}, "values": {"bufferView": 0}});
            }),
        ),
        (
            ExportRule::AccessorNotInTheGlbChunk,
            broken("cape.glb", 0, rest, |j, _, _| j["buffers"][0]["uri"] = json!("elsewhere.bin")),
        ),
        (
            ExportRule::AccessorNotInTheGlbChunk,
            broken("cape.glb", 0, rest, |j, _, a| j["accessors"][a]["count"] = json!(1_000_000)),
        ),
        (
            ExportRule::RowsDisagree,
            broken("cape.glb", 0, "particles.inverseMass", |j, _, a| j["accessors"][a]["count"] = json!(203)),
        ),
        (
            ExportRule::NonFinite,
            broken("cape.glb", 0, rest, |j, bin, a| put_f32(bin, offset_of(j, a) + 8, f32::NAN)),
        ),
        (
            ExportRule::NegativeInverseMass,
            broken("cape.glb", 0, "particles.inverseMass", |j, bin, a| {
                put_f32(bin, offset_of(j, a) + 4 * 50, -1.0)
            }),
        ),
        (
            ExportRule::NegativeRestLength,
            broken("cape.glb", 0, "constraints.distance.restLength", |j, bin, a| {
                put_f32(bin, offset_of(j, a) + 4 * 3, -0.1)
            }),
        ),
        (
            ExportRule::IndexOutsideItsArray,
            broken("cape.glb", 0, "constraints.distance.pairs", |j, bin, a| {
                put_u32(bin, offset_of(j, a) + 4, 9999)
            }),
        ),
        (
            ExportRule::IndexOutsideItsArray,
            broken("cape.glb", 0, "binding.triangle", |j, bin, a| put_u32(bin, offset_of(j, a), 99_999)),
        ),
        (
            ExportRule::JointOutsideSkin,
            broken("cape.glb", 0, "particles.pinJoints", |j, bin, a| {
                let at = offset_of(j, a);
                bin[at..at + 2].copy_from_slice(&200u16.to_le_bytes());
            }),
        ),
        (
            ExportRule::ColourEndsInvalid,
            broken("cape.glb", 0, "constraints.distance.colourEnds", |j, bin, a| {
                put_u32(bin, offset_of(j, a), 0)
            }),
        ),
        (
            ExportRule::RowsNotOnePerFreeParticle,
            broken("cape.glb", 0, "particles.inverseMass", |j, bin, a| {
                put_f32(bin, offset_of(j, a) + 4 * 150, 0.0)
            }),
        ),
        (
            ExportRule::BackstopClothNotInner,
            broken("skirt_cape.glb", 1, "backstop.sim.cloth", |j, bin, a| put_u32(bin, offset_of(j, a), 1)),
        ),
        (
            ExportRule::IndexOutsideItsArray,
            broken("skirt_cape.glb", 1, "backstop.sim.triangle", |j, bin, a| {
                put_u32(bin, offset_of(j, a), 99_999)
            }),
        ),
    ];
    for (case, (rule, bytes)) in cases.into_iter().enumerate() {
        let (got, text) = refusal(&bytes);
        assert_eq!(got, rule, "case {case}: {text}");
    }
}

/// Points accessor `a` at `rows` new rows (`row_bytes` each) at the end of the BIN chunk; `fill(row)` gives a
/// row's bytes.
fn grow(
    json: &mut Value,
    bin: &mut Vec<u8>,
    a: usize,
    rows: usize,
    row_bytes: usize,
    fill: impl Fn(usize) -> Vec<u8>,
) {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let at = bin.len();
    for row in 0..rows {
        let bytes = fill(row);
        assert_eq!(bytes.len(), row_bytes);
        bin.extend_from_slice(&bytes);
    }
    let views = json["bufferViews"].as_array_mut().unwrap();
    views.push(json!({"buffer": 0, "byteOffset": at, "byteLength": rows * row_bytes}));
    let view = views.len() - 1;
    json["accessors"][a]["bufferView"] = json!(view);
    json["accessors"][a]["byteOffset"] = json!(0);
    json["accessors"][a]["count"] = json!(rows);
    json["buffers"][0]["byteLength"] = json!(bin.len());
}

/// The accessor indices of the listed paths of the first cloth.
fn accessors(json: &Value, paths: &[&str]) -> Vec<usize> {
    paths
        .iter()
        .map(|path| {
            let mut node = &json["extensions"]["DARKINC_xpbd_cloth"]["cloths"][0];
            for key in path.split('.') {
                node = &node[key];
            }
            node.as_u64().unwrap() as usize
        })
        .collect()
}

/// `rows` zero rows in each array: a group of arrays that agree with one another.
fn zeros(json: &mut Value, bin: &mut Vec<u8>, group: &[(&str, usize)], rows: usize) {
    for (path, row_bytes) in group {
        let a = accessors(json, &[path])[0];
        grow(json, bin, a, rows, *row_bytes, |_| vec![0; *row_bytes]);
    }
}

#[test]
fn the_size_limits_are_refused_by_name() {
    let particles: [(&str, usize); 4] = [
        ("particles.rest", 12),
        ("particles.inverseMass", 4),
        ("particles.pinJoints", 8),
        ("particles.pinWeights", 16),
    ];
    let with = |edit: &dyn Fn(&mut Value, &mut Vec<u8>)| {
        let bytes = std::fs::read(fixtures().join("cape.glb")).unwrap();
        let (mut json, mut bin) = glb_parts(&bytes);
        edit(&mut json, &mut bin);
        glb_join(&json, &bin)
    };
    let cases: Vec<(ExportRule, Vec<u8>)> = vec![
        (
            ExportRule::TooManyParticles,
            with(&|j, b| {
                j["extensions"]["DARKINC_xpbd_cloth"]["cloths"][0]["particles"]
                    .as_object_mut()
                    .unwrap()
                    .remove("settled");
                j["extensions"]["DARKINC_xpbd_cloth"]["cloths"][0]["particles"]["count"] = json!(2049);
                zeros(j, b, &particles, 2049);
            }),
        ),
        (
            ExportRule::TooManyDistanceConstraints,
            with(&|j, b| {
                zeros(
                    j,
                    b,
                    &[
                        ("constraints.distance.pairs", 8),
                        ("constraints.distance.restLength", 4),
                        ("constraints.distance.compliance", 4),
                    ],
                    16385,
                );
            }),
        ),
        (
            ExportRule::TooManyBendStencils,
            with(&|j, b| {
                zeros(
                    j,
                    b,
                    &[
                        ("constraints.bend.ids", 16),
                        ("constraints.bend.weights", 16),
                        ("constraints.bend.restResidual", 12),
                        ("constraints.bend.compliance", 4),
                    ],
                    8193,
                );
            }),
        ),
        (
            ExportRule::TooManyCapsules,
            with(&|j, b| {
                zeros(
                    j,
                    b,
                    &[
                        ("colliders.capsules.joint", 2),
                        ("colliders.capsules.a", 12),
                        ("colliders.capsules.b", 12),
                        ("colliders.capsules.radiusA", 4),
                        ("colliders.capsules.radiusB", 4),
                    ],
                    33,
                );
            }),
        ),
        (
            // The first capsule's radius at its end `a` widened past its length: its end sphere holds the other.
            ExportRule::CapsuleEndInsideOther,
            with(&|j, b| {
                let [joint, radius] =
                    accessors(j, &["colliders.capsules.joint", "colliders.capsules.radiusA"])[..]
                else {
                    unreachable!()
                };
                assert!(j["accessors"][joint]["count"].as_u64().unwrap() > 0, "the cape has capsules");
                put_f32(b, offset_of(j, radius), 1.0e3);
            }),
        ),
        (
            // Three cloths of 2048 particles, as many of them free as the tethers need: 6144 in all.
            ExportRule::TooManyParticlesInCharacter,
            with(&|j, b| {
                j["extensions"]["DARKINC_xpbd_cloth"]["cloths"][0]["particles"]
                    .as_object_mut()
                    .unwrap()
                    .remove("settled");
                j["extensions"]["DARKINC_xpbd_cloth"]["cloths"][0]["particles"]["count"] = json!(2048);
                zeros(
                    j,
                    b,
                    &[("particles.rest", 12), ("particles.pinJoints", 8), ("particles.pinWeights", 16)],
                    2048,
                );
                let tethers = j["accessors"][accessors(j, &["constraints.tether.particle"])[0]]["count"]
                    .as_u64()
                    .unwrap();
                let a = accessors(j, &["particles.inverseMass"])[0];
                grow(j, b, a, 2048, 4, |row| {
                    if (row as u64) < tethers {
                        1.0_f32.to_le_bytes().to_vec()
                    } else {
                        0.0_f32.to_le_bytes().to_vec()
                    }
                });
                let first = cloth(j).clone();
                j["extensions"]["DARKINC_xpbd_cloth"]["cloths"] = Value::Array(vec![first; 3]);
            }),
        ),
    ];
    for (case, (rule, bytes)) in cases.into_iter().enumerate() {
        let (got, text) = refusal(&bytes);
        assert_eq!(got, rule, "case {case}: {text}");
    }
}

/// The `u32` at row `row` of the accessor of `path` in the cape fixture's cloth.
fn cape_u32(path: &str, row: usize) -> u32 {
    let (json, bin) = glb_parts(&std::fs::read(fixtures().join("cape.glb")).unwrap());
    let mut node = &json["extensions"]["DARKINC_xpbd_cloth"]["cloths"][0];
    for key in path.split('.') {
        node = &node[key];
    }
    let at = offset_of(&json, node.as_u64().unwrap() as usize) + 4 * row;
    u32::from_le_bytes(bin[at..at + 4].try_into().unwrap())
}

#[test]
fn every_garment_bone_rule_has_its_writers_name() {
    const STENCIL_MAX: usize = 24;
    let own = cape_u32("bones.particle", 0);
    // A bone whose stencil has padding rows to break.
    let short = (0..79).find(|&g| (cape_u32("bones.stencilCount", g) as usize) < STENCIL_MAX).unwrap();
    let padding = short * STENCIL_MAX + cape_u32("bones.stencilCount", short) as usize;
    let (garment_node, keyed_node) = (cape_u32("bones.node", 0), cape_u32("bones.node", 3));
    let cases: Vec<(ExportRule, &str, Vec<u8>)> = vec![
        (
            ExportRule::BoneStencilOverLimit,
            "bone_stencil_over_limit",
            broken("cape.glb", 0, "bones.stencilCount", |j, bin, a| put_u32(bin, offset_of(j, a), 25)),
        ),
        (
            ExportRule::BoneStencilMalformed,
            "bone_stencil_malformed",
            broken("cape.glb", 0, "bones.stencilCount", |j, bin, a| put_u32(bin, offset_of(j, a), 1)),
        ),
        (
            ExportRule::BoneStencilMalformed,
            "bone_stencil_malformed",
            broken("cape.glb", 0, "bones.stencil", |j, bin, a| put_u32(bin, offset_of(j, a), own)),
        ),
        (
            ExportRule::BoneStencilMalformed,
            "bone_stencil_malformed",
            broken("cape.glb", 0, "bones.stencil", |j, bin, a| {
                put_u32(bin, offset_of(j, a) + 4 * padding, 0)
            }),
        ),
        (
            ExportRule::BoneStencilMalformed,
            "bone_stencil_malformed",
            broken("cape.glb", 0, "bones.stencilRest", |j, bin, a| {
                put_f32(bin, offset_of(j, a) + 12 * padding, 1e-3)
            }),
        ),
        (
            ExportRule::IndexOutsideItsArray,
            "index_outside_its_array",
            broken("cape.glb", 0, "bones.stencil", |j, bin, a| put_u32(bin, offset_of(j, a), 317)),
        ),
        (
            ExportRule::IndexOutsideItsArray,
            "index_outside_its_array",
            broken("cape.glb", 0, "bones.particle", |j, bin, a| put_u32(bin, offset_of(j, a), 317)),
        ),
        (
            ExportRule::RowsDisagree,
            "rows_disagree",
            broken("cape.glb", 0, "bones.stencil", |j, _, a| {
                j["accessors"][a]["count"] = json!(78 * STENCIL_MAX)
            }),
        ),
        (
            ExportRule::BoneNodeNotInSkin,
            "bone_node_not_in_skin",
            broken("cape.glb", 0, "bones.node", |j, bin, a| {
                let garment = cloth(j)["node"].as_u64().unwrap() as u32;
                put_u32(bin, offset_of(j, a), garment)
            }),
        ),
        (
            ExportRule::BoneNodeRepeated,
            "bone_node_repeated",
            broken("cape.glb", 0, "bones.node", |j, bin, a| put_u32(bin, offset_of(j, a) + 4, garment_node)),
        ),
        (
            ExportRule::SkinOverJointLimit,
            "cloth_skin_over_joint_limit",
            tampered("cape.glb", |j| {
                let joints = j["skins"][1]["joints"].as_array_mut().unwrap();
                let first = joints[0].clone();
                joints.extend(std::iter::repeat_n(first, 256 - 101 + 1));
            }),
        ),
        (
            // A pinned particle carried by a garment bone: the spec puts the pins on the body's joints.
            ExportRule::JointOutsideSkin,
            "joint_outside_skin",
            broken("cape.glb", 0, "particles.pinJoints", |j, bin, a| {
                let at = offset_of(j, a);
                bin[at..at + 2].copy_from_slice(&22_u16.to_le_bytes());
            }),
        ),
        (
            // A clip that keys a garment bone would fight the cloth.
            ExportRule::GarmentBoneKeyed,
            "garment_bone_keyed",
            tampered("cape.glb", |j| {
                let input = cloth(j)["particles"]["inverseMass"].clone();
                let output = cloth(j)["particles"]["pinWeights"].clone();
                j["animations"] = json!([{
                    "name": "wave",
                    "channels": [{ "sampler": 0, "target": { "node": keyed_node, "path": "rotation" } }],
                    "samplers": [{ "input": input, "output": output }],
                }]);
            }),
        ),
    ];
    for (case, (rule, name, bytes)) in cases.into_iter().enumerate() {
        let (got, text) = refusal(&bytes);
        assert_eq!(got, rule, "case {case}: {text}");
        assert_eq!(got.name(), name);
        if rule == ExportRule::GarmentBoneKeyed {
            assert!(text.contains("\"wave\"") && text.contains("gb_garment_0_cape_p"), "{text}");
        }
    }
}

#[test]
fn a_clip_that_keys_only_the_body_is_read() {
    let bytes = tampered("cape.glb", |j| {
        let input = cloth(j)["particles"]["inverseMass"].clone();
        let output = cloth(j)["particles"]["pinWeights"].clone();
        let spine = j["skins"][1]["joints"][20].clone();
        j["animations"] = json!([{
            "name": "nod",
            "channels": [{ "sampler": 0, "target": { "node": spine, "path": "rotation" } }],
            "samplers": [{ "input": input, "output": output }],
        }]);
    });
    assert!(read_bytes(&bytes).unwrap().is_some());
}

#[test]
fn a_backstop_may_read_four_cloths_and_no_more() {
    // [skirt x5, cape]: the cape's 23 rows read cloths 0..4, five distinct cloths below it.
    let bytes = std::fs::read(fixtures().join("skirt_cape.glb")).unwrap();
    let (mut json, mut bin) = glb_parts(&bytes);
    let cloths = json["extensions"]["DARKINC_xpbd_cloth"]["cloths"].as_array().unwrap().clone();
    let mut list = vec![cloths[0].clone(); 5];
    list.push(cloths[1].clone());
    let sim = list[5]["backstop"]["sim"]["cloth"].as_u64().unwrap() as usize;
    json["extensions"]["DARKINC_xpbd_cloth"]["cloths"] = Value::Array(list);
    let at = offset_of(&json, sim);
    for row in 0..5 {
        put_u32(&mut bin, at + 4 * row, row as u32);
    }
    let (rule, text) = refusal(&glb_join(&json, &bin));
    assert_eq!(rule, ExportRule::TooManyLayersBelow, "{text}");
}

#[test]
fn a_refusal_names_the_cloth_and_the_field() {
    let bytes = broken("cape.glb", 0, "constraints.tether.maxLength", |j, _, a| {
        j["accessors"][a]["type"] = json!("VEC3")
    });
    let (rule, text) = refusal(&bytes);
    assert_eq!(rule, ExportRule::AccessorTypeMismatch);
    assert!(text.contains("garment_0_cape") && text.contains("constraints.tether.maxLength"), "{text}");
}

/// How far outside the skin surface the ceiling of [`with_ceiling`] lies, and each row's standoff, file units.
const CEILING_OFFSET: f32 = 0.03;
const CEILING_STANDOFF: f32 = 0.005;

#[test]
fn a_ceiling_reads_back_as_written_and_each_ceiling_refusal_has_its_writers_name() {
    let ceiling = with_ceiling("cape.glb", CEILING_OFFSET, CEILING_STANDOFF);
    let file = read_bytes(&ceiling).unwrap().unwrap();
    let (c, surface) = (&file.cloths[0], file.surface.as_ref().unwrap());
    let free: Vec<u32> =
        (0..c.rig.inverse_mass.len() as u32).filter(|&i| c.rig.inverse_mass[i as usize] > 0.0).collect();
    assert_eq!(c.rig.ceiling_particle, free);
    assert!(c.rig.ceiling_standoff_m.iter().all(|&s| s == CEILING_STANDOFF));
    let read = c.ceiling.as_ref().expect("the ceiling was read");
    assert_eq!(
        (read.joints.as_slice(), read.weights.as_slice()),
        (surface.joints.as_slice(), surface.weights.as_slice())
    );
    let inward: Vec<[u32; 3]> = surface.triangles.iter().map(|t| [t[0], t[2], t[1]]).collect();
    assert_eq!(read.triangles, inward);
    for (shell, skin) in read.position.iter().zip(&surface.position) {
        let d = (0..3).map(|k| (shell[k] - skin[k]).powi(2)).sum::<f32>().sqrt();
        assert!((d - CEILING_OFFSET).abs() < 1e-5, "a shell vertex {d} off the skin");
    }
    let pinned = c.rig.inverse_mass.iter().position(|&w| w == 0.0).unwrap() as u32;

    let on = |path: &str, edit: &dyn Fn(&mut Value, &mut Vec<u8>, usize)| {
        broken_bytes(&ceiling, 0, path, |j, b, a| edit(j, b, a))
    };
    let remove = |key: &'static str| {
        move |j: &mut Value, _: &mut Vec<u8>, _: usize| {
            let (group, field) = key.rsplit_once('.').unwrap_or(("", key));
            let mut node = &mut cloth(j)["ceiling"];
            for k in group.split('.').filter(|k| !k.is_empty()) {
                node = &mut node[k];
            }
            node.as_object_mut().unwrap().remove(field);
        }
    };
    let one_fewer = |j: &mut Value, _: &mut Vec<u8>, a: usize| {
        j["accessors"][a]["count"] = json!(j["accessors"][a]["count"].as_u64().unwrap() - 1)
    };
    let too_big = {
        let (mut j, mut b) = glb_parts(&ceiling);
        let group = [
            ("ceiling.surface.position", 12),
            ("ceiling.surface.joints", 8),
            ("ceiling.surface.weights", 16),
        ];
        zeros(&mut j, &mut b, &group, export::MAX_SURFACE_VERTICES + 1);
        glb_join(&j, &b)
    };
    let cases: Vec<(ExportRule, Vec<u8>)> = vec![
        (ExportRule::MissingAccessor, on("ceiling.standoff", &remove("standoff"))),
        (ExportRule::MissingAccessor, on("ceiling.surface.triangles", &remove("surface.triangles"))),
        (ExportRule::RowsDisagree, on("ceiling.standoff", &one_fewer)),
        (ExportRule::RowsDisagree, on("ceiling.surface.position", &one_fewer)),
        (ExportRule::NonFinite, on("ceiling.standoff", &|j, b, a| put_f32(b, offset_of(j, a), f32::NAN))),
        (
            ExportRule::NonFinite,
            on("ceiling.surface.position", &|j, b, a| put_f32(b, offset_of(j, a) + 16, f32::NAN)),
        ),
        (
            ExportRule::IndexOutsideItsArray,
            on("ceiling.particle", &|j, b, a| put_u32(b, offset_of(j, a), 317)),
        ),
        (
            ExportRule::IndexOutsideItsArray,
            on("ceiling.surface.triangles", &|j, b, a| put_u32(b, offset_of(j, a) + 4, 99_999)),
        ),
        (
            ExportRule::BackstopRowsNotPartitioned,
            on("ceiling.particle", &|j, b, a| put_u32(b, offset_of(j, a) + 4, free[0])),
        ),
        (
            ExportRule::CeilingOnPinnedParticle,
            on("ceiling.particle", &|j, b, a| put_u32(b, offset_of(j, a), pinned)),
        ),
        (
            ExportRule::NegativeStandoff,
            on("ceiling.standoff", &|j, b, a| put_f32(b, offset_of(j, a) + 8, -0.01)),
        ),
        (
            ExportRule::JointOutsideSkin,
            on("ceiling.surface.joints", &|j, b, a| {
                let at = offset_of(j, a);
                b[at..at + 2].copy_from_slice(&200_u16.to_le_bytes());
            }),
        ),
        (
            ExportRule::CeilingWithoutBackstop,
            on("ceiling.particle", &|j, _, _| {
                cloth(j).as_object_mut().unwrap().remove("backstop");
            }),
        ),
        (ExportRule::SurfaceTooBig, too_big),
    ];
    for (case, (rule, bytes)) in cases.into_iter().enumerate() {
        let (got, text) = refusal(&bytes);
        assert_eq!(got, rule, "case {case}: {text}");
        assert!(text.contains("ceiling"), "case {case}: the refusal does not name the ceiling: {text}");
    }
}

#[test]
fn every_rule_name_is_the_writers() {
    // The strings of `cloth_export.py`'s `RULE_*` constants.
    let writers = [
        "too_many_particles",
        "too_many_particles_in_character",
        "too_many_distance_constraints",
        "too_many_bend_stencils",
        "too_many_capsules",
        "capsule_end_sphere_inside_other",
        "too_many_cloths",
        "too_many_layers_below",
        "skinning_matrix_not_unit_scale",
        "joint_outside_skin",
        "index_outside_its_array",
        "negative_rest_length",
        "negative_inverse_mass",
        "non_finite",
        "missing_accessor",
        "accessor_type_mismatch",
        "accessor_not_in_the_glb_chunk",
        "accessor_is_sparse_or_strided",
        "unknown_spec_version",
        "solver_is_not_the_reference_step",
        "rows_disagree",
        "rows_not_one_per_free_particle",
        "colour_ends_invalid",
        "backstop_cloth_not_inner",
        "backstop_rows_not_partitioned",
        "cloth_names_no_skin",
        "extension_required_not_used",
        "backstop_surface_missing",
        "surface_skin_differs",
        "surface_not_read_by_any_cloth",
        "surface_too_big",
        "negative_standoff",
        "surface_constant_invalid",
        "surface_triangles_invalid",
        "ceiling_on_pinned_particle",
        "ceiling_without_backstop",
        "spec_version_superseded",
        "bone_stencil_over_limit",
        "bone_stencil_malformed",
        "bone_node_not_in_skin",
        "bone_node_repeated",
        "cloth_skin_over_joint_limit",
    ];
    use ExportRule::*;
    let ours = [
        TooManyParticles,
        TooManyParticlesInCharacter,
        TooManyDistanceConstraints,
        TooManyBendStencils,
        TooManyCapsules,
        CapsuleEndInsideOther,
        TooManyCloths,
        TooManyLayersBelow,
        SkinningMatrixNotUnitScale,
        JointOutsideSkin,
        IndexOutsideItsArray,
        NegativeRestLength,
        NegativeInverseMass,
        NonFinite,
        MissingAccessor,
        AccessorTypeMismatch,
        AccessorNotInTheGlbChunk,
        AccessorIsSparseOrStrided,
        UnknownSpecVersion,
        SolverIsNotTheReferenceStep,
        RowsDisagree,
        RowsNotOnePerFreeParticle,
        ColourEndsInvalid,
        BackstopClothNotInner,
        BackstopRowsNotPartitioned,
        ClothNamesNoSkin,
        ExtensionRequiredNotUsed,
        SurfaceMissing,
        SurfaceSkinDiffers,
        SurfaceNotReadByAnyCloth,
        SurfaceTooBig,
        NegativeStandoff,
        SurfaceConstantInvalid,
        SurfaceTrianglesInvalid,
        CeilingOnPinnedParticle,
        CeilingWithoutBackstop,
        SpecVersionSuperseded,
        BoneStencilOverLimit,
        BoneStencilMalformed,
        BoneNodeNotInSkin,
        BoneNodeRepeated,
        SkinOverJointLimit,
    ];
    assert_eq!(ours.map(ExportRule::name), writers);
}
