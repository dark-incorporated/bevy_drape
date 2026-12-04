//! The pose layer on the fixture's cape: the skinning of the pins, the backstop and the colliders, and the stack that
//! steps a cape over a skirt.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::gltf::gltf::Gltf;
use bevy::math::{Mat4, Quat, Vec3};
use bevy_drape::skin::{Skinning, pose_layer};
use bevy_drape::{ClothStack, Pose, Rig};
use common::*;

fn fixture(name: &str) -> bevy_drape::export::ClothFile {
    let bytes = std::fs::read(fixtures().join(name)).unwrap();
    bevy_drape::export::read(&Gltf::from_slice_without_validation(&bytes).unwrap()).unwrap().unwrap()
}

const JOINTS: usize = 22;
/// A normal recomputed from corners that a move of 2 has pushed to coordinates of ulp 2.4e-7 is good to that over an
/// edge of a centimetre, which is how short the fixture's are: 2.4e-7 / 1e-2, times a few. Measured, 2.6e-5.
const NORMAL_TOL: f32 = 1.0e-4;
const IDENTITY: Skinning = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// A quarter turn about +y then a move: `p -> (z, y, -x) + t`.
fn quarter_turn(t: [f32; 3]) -> Skinning {
    [[0.0, 0.0, 1.0, t[0]], [0.0, 1.0, 0.0, t[1]], [-1.0, 0.0, 0.0, t[2]]]
}

fn near(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

/// The plane over a triangle, written with glam and apart from the crate: the point of the triangle at `share`
/// moved `standoff` along its unit normal, and that normal.
fn plane(corners: [Vec3; 3], share: [f32; 3], standoff: f32) -> (Vec3, Vec3) {
    let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]).normalize();
    (corners[0] * share[0] + corners[1] * share[1] + corners[2] * share[2] + normal * standoff, normal)
}

/// The plane of skin row `k` of the cloth's backstop with every vertex at `at(vertex)`.
fn skin_plane(b: &bevy_drape::export::BackstopSkin, k: usize, at: impl Fn(usize) -> Vec3) -> (Vec3, Vec3) {
    plane(b.corner[k].map(|v| at(v as usize)), b.share[k], b.standoff[k])
}

#[test]
fn the_rest_pose_leaves_everything_where_it_was() {
    let cloth = fixture("cape.glb").cloths.remove(0);
    let rig = Rig::new(cloth.rig.clone()).unwrap();
    let mut pose = Pose::zeros(&rig);
    pose_layer(&cloth, &rig.arrays().rest, &[IDENTITY; JOINTS], &mut Vec::new(), &mut pose).unwrap();
    // Skin weights sum to 1 to a few ulps: the blend of identity matrices is the point.
    for (target, rest) in pose.target.iter().zip(&rig.arrays().rest) {
        assert!(near(*target, *rest, 1.0e-6), "{target:?} vs {rest:?}");
    }
    let b = cloth.backstop.as_ref().unwrap();
    assert_eq!(b.rows.len(), pose.backstop_position.len(), "the cape has no row that reads another cloth");
    for (k, &row) in b.rows.iter().enumerate() {
        let (point, normal) = skin_plane(b, k, |v| Vec3::from_array(b.position[v]));
        assert!(near(pose.backstop_position[row as usize], point.to_array(), 1.0e-5));
        assert!(near(pose.backstop_normal[row as usize], normal.to_array(), 1.0e-5));
        let n = pose.backstop_normal[row as usize];
        assert!(
            ((n[0] * n[0] + n[1] * n[1]) + n[2] * n[2] - 1.0).abs() < 1.0e-6,
            "a backstop normal is unit"
        );
    }
    assert!(!cloth.capsules.is_empty());
    for (i, c) in cloth.capsules.iter().enumerate() {
        assert_eq!(
            (pose.capsule_a[i], pose.capsule_b[i]),
            (c.a, c.b),
            "a capsule's ends are exact at the identity"
        );
    }
}

#[test]
fn a_rigid_motion_of_every_joint_moves_every_output_the_same_way() {
    let cloth = fixture("cape.glb").cloths.remove(0);
    let rig = Rig::new(cloth.rig.clone()).unwrap();
    let t = [0.5, -0.25, 2.0];
    let m = quarter_turn(t);
    let mut pose = Pose::zeros(&rig);
    pose_layer(&cloth, &rig.arrays().rest, &[m; JOINTS], &mut Vec::new(), &mut pose).unwrap();
    let moved = |p: [f32; 3]| [p[2] + t[0], p[1] + t[1], -p[0] + t[2]];
    for (target, rest) in pose.target.iter().zip(&rig.arrays().rest) {
        assert!(near(*target, moved(*rest), 1.0e-5));
    }
    let b = cloth.backstop.as_ref().unwrap();
    for (k, &row) in b.rows.iter().enumerate() {
        let (point, normal) = skin_plane(b, k, |v| Vec3::from_array(b.position[v]));
        assert!(near(pose.backstop_position[row as usize], moved(point.to_array()), 1.0e-5));
        // A direction turns and does not move.
        let n = normal.to_array();
        assert!(near(pose.backstop_normal[row as usize], [n[2], n[1], -n[0]], NORMAL_TOL));
    }
    for (i, c) in cloth.capsules.iter().enumerate() {
        assert!(near(pose.capsule_a[i], moved(c.a), 1.0e-5) && near(pose.capsule_b[i], moved(c.b), 1.0e-5));
    }
}

#[test]
fn matrices_that_do_not_make_a_pose_are_refused() {
    let cloth = fixture("cape.glb").cloths.remove(0);
    let rig = Rig::new(cloth.rig.clone()).unwrap();
    let mut pose = Pose::zeros(&rig);
    let mut mats = [IDENTITY; JOINTS];
    mats[3][1][1] = f32::NAN;
    assert!(pose_layer(&cloth, &rig.arrays().rest, &mats, &mut Vec::new(), &mut pose).is_err());
}

#[test]
fn a_backstop_triangle_that_has_no_area_in_a_pose_is_refused_by_cloth_and_row() {
    let mut cloth = fixture("cape.glb").cloths.remove(0);
    let rig = Rig::new(cloth.rig.clone()).unwrap();
    let mut pose = Pose::zeros(&rig);
    let b = cloth.backstop.as_mut().unwrap();
    let row = b.rows[0];
    b.corner[0] = [b.corner[0][0]; 3];
    let error =
        pose_layer(&cloth, &rig.arrays().rest, &[IDENTITY; JOINTS], &mut Vec::new(), &mut pose).unwrap_err();
    assert!(error.detail.contains(&format!("backstop row {row}")) && error.detail.contains("zero area"));
}

#[test]
fn a_stack_steps_the_same_bits_every_time() {
    let file = fixture("skirt_cape.glb");
    let mats = [IDENTITY; JOINTS];
    let run = || {
        let mut stack = ClothStack::new(file.cloths.clone()).unwrap();
        let both: [&[Skinning]; 2] = [&mats, &mats];
        stack.place(&both, &[JOINTS, JOINTS]).unwrap();
        for _ in 0..30 {
            stack.step(&both, &[JOINTS, JOINTS], 8).unwrap();
        }
        stack.layers().iter().map(|l| l.state.x.clone()).collect::<Vec<_>>()
    };
    let (a, b) = (run(), run());
    assert_eq!(a, b);
    assert!(a.iter().flatten().flatten().all(|v| v.is_finite()));
}

/// Cuts the rows of `cloth` that read a cloth below: each is put on the skin triangle of the nearest of the cloth's
/// own skin rows (by rest position of their particles), so that the cloth keeps a surface where it read another cloth.
fn cut_rows(cloth: &mut bevy_drape::export::FileCloth) {
    let b = cloth.backstop.as_mut().unwrap();
    let at = |row: u32| Vec3::from_array(cloth.rig.rest[cloth.rig.backstop_particle[row as usize] as usize]);
    for read in core::mem::take(&mut cloth.sim_rows) {
        let donor = (0..b.rows.len())
            .min_by(|&i, &j| {
                at(b.rows[i]).distance(at(read.row)).total_cmp(&at(b.rows[j]).distance(at(read.row)))
            })
            .unwrap();
        b.rows.push(read.row);
        b.corner.push(b.corner[donor]);
        b.share.push(b.share[donor]);
        b.standoff.push(b.standoff[donor]);
    }
}

/// How many of the cape's rows that read the skirt have the cape's particle behind the skirt triangle they read,
/// after a second with the skirt's skin moved 3 cm along x and the cape's left where it was (`read_the_skirt`: the
/// cape's rows keep reading the skirt; else they are cut and the cape keeps a surface its own skin gave it).
fn behind_the_skirt(read_the_skirt: bool) -> (usize, usize) {
    let file = fixture("skirt_cape.glb");
    let still = [IDENTITY; JOINTS];
    let mut moved = still;
    moved.iter_mut().for_each(|m| m[0][3] = 0.03);
    let mut cloths = file.cloths.clone();
    if !read_the_skirt {
        cut_rows(&mut cloths[1]);
    }
    let mut stack = ClothStack::new(cloths).unwrap();
    let both: [&[Skinning]; 2] = [&moved, &still];
    stack.place(&both, &[JOINTS, JOINTS]).unwrap();
    for _ in 0..60 {
        stack.step(&both, &[JOINTS, JOINTS], 8).unwrap();
    }
    let (skirt, cape) = (&stack.layers()[0], &stack.layers()[1]);
    let mut behind = 0;
    for row in &file.cloths[1].sim_rows {
        let [a, b, c] = skirt.cloth.triangles[row.triangle as usize].map(|i| skirt.state.x[i as usize]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let particle = cape.cloth.rig.backstop_particle[row.row as usize] as usize;
        let d = cape.state.x[particle];
        if (d[0] - a[0]) * n[0] + (d[1] - a[1]) * n[1] + (d[2] - a[2]) * n[2] < 0.0 {
            behind += 1;
        }
    }
    (behind, file.cloths[1].sim_rows.len())
}

#[test]
fn a_cape_over_a_moving_skirt_is_held_outside_it_only_by_reading_it() {
    let (with, rows) = behind_the_skirt(true);
    let (without, _) = behind_the_skirt(false);
    assert_eq!(with, 0, "reading the skirt keeps all {rows} of the rows' particles outside it");
    assert!(without > 0, "the check is only a check if cutting the rows lets the cape into the skirt");
}

// ---------------------------------------------------------------------------------------------------------------
// Single joints, against a linear-blend skin written here from the glTF alone.
//
// Moving the whole skeleton rigidly gives every joint the same matrix, so a wrong joint index or a wrong inverse
// bind matrix would still pass. Here one joint at a time is turned and the plugin's output is compared with a
// skin that reads `JOINTS_0`, `WEIGHTS_0`, the skin's `joints` and `inverseBindMatrices` and the node tree out of
// the GLB itself, and shares no code with the plugin.
//
// Tolerance, fixed before the first run: 1e-4 file units (a tenth of a millimetre on the fixture's 1.8 m body; the
// matrices are f32 and every product is of order one, so the rounding is a few 1e-6). A joint's pose must also move
// at least `MIN_MOVERS` of the checked points by `MIN_MOVE` or more, so a pose that left them where they were
// (and so would pass a wrong mapping) is refused.
// ---------------------------------------------------------------------------------------------------------------

use bevy::asset::{Assets, Handle};
use bevy::ecs::name::Name;
use bevy::ecs::prelude::{Entity, With};
use bevy::mesh::{Mesh, Mesh3d, VertexAttributeValues};
use bevy::transform::components::{GlobalTransform, Transform};
use bevy_drape::ClothRuntime;

/// How far a skinned vertex or a pin may be from the independent skin, in the file's units.
const SKIN_TOL: f32 = 1.0e-4;
/// A pose moves a checked point if it ends this far from where the rest pose has it, in the file's units.
const MIN_MOVE: f32 = 5.0e-3;
/// How many checked points a pose must move.
const MIN_MOVERS: usize = 5;
/// The angle each joint is turned through, radians, about a skew axis so that no axis of a matrix is spared.
const TURN_RAD: f32 = 0.7;
/// Frames the turn is spread over (the cloth hangs from the pins, so a jump would only make it work harder).
const RAMP_FRAMES: u32 = 12;
const NONE: u32 = u32::MAX;

/// A GLB read by hand.
struct Glb {
    json: serde_json::Value,
    bin: Vec<u8>,
}

impl Glb {
    fn open(name: &str) -> Self {
        let (json, bin) = glb_parts(&std::fs::read(fixtures().join(name)).unwrap());
        Glb { json, bin }
    }

    /// An accessor's values, flattened (tightly packed, no stride, as the fixtures are).
    fn values(&self, index: usize) -> (Vec<f64>, usize) {
        let a = &self.json["accessors"][index];
        let view = &self.json["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
        assert!(view.get("byteStride").is_none(), "the reader assumes tightly packed views");
        let width = match a["type"].as_str().unwrap() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            other => panic!("{other}"),
        };
        let size = match a["componentType"].as_u64().unwrap() {
            5121 => 1,
            5123 => 2,
            5125 | 5126 => 4,
            other => panic!("{other}"),
        };
        let at = view["byteOffset"].as_u64().unwrap_or(0) as usize
            + a["byteOffset"].as_u64().unwrap_or(0) as usize;
        let count = a["count"].as_u64().unwrap() as usize * width;
        let b = &self.bin[at..at + count * size];
        let v = (0..count)
            .map(|i| {
                let c = &b[i * size..(i + 1) * size];
                match a["componentType"].as_u64().unwrap() {
                    5121 => c[0] as f64,
                    5123 => u16::from_le_bytes(c.try_into().unwrap()) as f64,
                    5125 => u32::from_le_bytes(c.try_into().unwrap()) as f64,
                    _ => f32::from_le_bytes(c.try_into().unwrap()) as f64,
                }
            })
            .collect();
        (v, width)
    }

    fn floats(&self, index: usize) -> Vec<f32> {
        self.values(index).0.into_iter().map(|x| x as f32).collect()
    }

    fn ints(&self, index: usize) -> Vec<u32> {
        self.values(index).0.into_iter().map(|x| x as u32).collect()
    }

    fn node_index(&self, name: &str) -> usize {
        self.json["nodes"].as_array().unwrap().iter().position(|n| n["name"] == name).unwrap()
    }

    /// The rest rotation of a node (identity when the file gives none).
    fn rest_rotation(&self, node: usize) -> Quat {
        match self.json["nodes"][node].get("rotation") {
            Some(r) => {
                let r: Vec<f32> = r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
                Quat::from_xyzw(r[0], r[1], r[2], r[3])
            }
            None => Quat::IDENTITY,
        }
    }

    /// The world matrix of `node`, its rotation replaced by `turned[node]` where given.
    fn world(&self, node: usize, turned: &[(usize, Quat)]) -> Mat4 {
        let nodes = self.json["nodes"].as_array().unwrap();
        let parent = nodes.iter().position(|n| {
            n["children"].as_array().is_some_and(|c| c.iter().any(|k| k.as_u64().unwrap() as usize == node))
        });
        let n = &nodes[node];
        let vec3 = |key: &str, default: Vec3| match n.get(key) {
            Some(t) => {
                let t: Vec<f32> = t.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
                Vec3::new(t[0], t[1], t[2])
            }
            None => default,
        };
        assert!(n.get("matrix").is_none(), "the reader takes translation, rotation and scale");
        let rotation = turned.iter().find(|(k, _)| *k == node).map_or(self.rest_rotation(node), |(_, q)| *q);
        let local = Mat4::from_scale_rotation_translation(
            vec3("scale", Vec3::ONE),
            rotation,
            vec3("translation", Vec3::ZERO),
        );
        parent.map_or(local, |p| self.world(p, turned) * local)
    }

    /// `joint_world * inverse_bind` for each slot of the skin.
    fn skinning(&self, turned: &[(usize, Quat)]) -> Vec<Mat4> {
        let skin = &self.json["skins"][0];
        let ibm = self.floats(skin["inverseBindMatrices"].as_u64().unwrap() as usize);
        skin["joints"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(slot, node)| {
                let node = node.as_u64().unwrap() as usize;
                self.world(node, turned)
                    * Mat4::from_cols_array(ibm[slot * 16..slot * 16 + 16].try_into().unwrap())
            })
            .collect()
    }
}

/// Linear blend skinning: `sum_k w_k M[j_k] p`.
fn blend(m: &[Mat4], joints: &[u32], weights: &[f32], p: Vec3) -> Vec3 {
    (0..4).map(|k| m[joints[k] as usize].transform_point3(p) * weights[k]).fold(Vec3::ZERO, |a, b| a + b)
}

/// A backstop row on the skin: its index, its triangle's three vertices (bind-pose position, joints and weights)
/// and its share of the triangle and standoff.
struct StopRow {
    row: usize,
    corners: [(Vec3, Vec<u32>, Vec<f32>); 3],
    share: [f32; 3],
    standoff: f32,
}

/// One cloth's points the pose layer places or the CPU skins: the pins, and the vertices bound to nothing.
struct Cloth {
    /// Pin particle, its rest position, joints and weights.
    pins: Vec<(usize, Vec3, Vec<u32>, Vec<f32>)>,
    /// Vertex, its bind-pose position, joints and weights.
    skinned: Vec<(usize, Vec3, Vec<u32>, Vec<f32>)>,
    /// Capsule joint (a slot of the skin) and its two end points.
    capsules: Vec<(usize, Vec3, Vec3)>,
    /// Backstop rows the body carries (the ones that read no other cloth).
    backstop: Vec<StopRow>,
}

fn cloth_points(glb: &Glb, cloth: usize) -> Cloth {
    let ext = &glb.json["extensions"]["DARKINC_xpbd_cloth"]["cloths"][cloth];
    let at = |v: &serde_json::Value| v.as_u64().unwrap() as usize;
    let particles = &ext["particles"];
    let (rest, inverse_mass) =
        (glb.floats(at(&particles["rest"])), glb.floats(at(&particles["inverseMass"])));
    let (pin_joints, pin_weights) =
        (glb.ints(at(&particles["pinJoints"])), glb.floats(at(&particles["pinWeights"])));
    let pins = (0..inverse_mass.len())
        .filter(|p| inverse_mass[*p] == 0.0)
        .map(|p| {
            (
                p,
                Vec3::new(rest[3 * p], rest[3 * p + 1], rest[3 * p + 2]),
                pin_joints[4 * p..4 * p + 4].to_vec(),
                pin_weights[4 * p..4 * p + 4].to_vec(),
            )
        })
        .collect();
    let attributes = &glb.json["meshes"][cloth]["primitives"][0]["attributes"];
    let position = glb.floats(at(&attributes["POSITION"]));
    let (joints, weights) = (glb.ints(at(&attributes["JOINTS_0"])), glb.floats(at(&attributes["WEIGHTS_0"])));
    let (particle, triangle) =
        (glb.ints(at(&ext["binding"]["particle"])), glb.ints(at(&ext["binding"]["triangle"])));
    let skinned = (0..particle.len())
        .filter(|v| particle[*v] == NONE && triangle[*v] == NONE)
        .map(|v| {
            (
                v,
                Vec3::new(position[3 * v], position[3 * v + 1], position[3 * v + 2]),
                joints[4 * v..4 * v + 4].to_vec(),
                weights[4 * v..4 * v + 4].to_vec(),
            )
        })
        .collect();
    let vec3s = |k: &serde_json::Value| -> Vec<Vec3> {
        glb.floats(at(k)).chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect()
    };
    let capsule = &ext["colliders"]["capsules"];
    let (capsule_joint, a, b) = (glb.ints(at(&capsule["joint"])), vec3s(&capsule["a"]), vec3s(&capsule["b"]));
    let capsules = (0..capsule_joint.len()).map(|c| (capsule_joint[c] as usize, a[c], b[c])).collect();
    let stop = &ext["backstop"];
    let surface = &stop["surface"];
    let vertex = vec3s(&surface["position"]);
    let (vertex_joints, vertex_weights) =
        (glb.ints(at(&surface["joints"])), glb.floats(at(&surface["weights"])));
    let (rows, corner) = (glb.ints(at(&stop["skin"]["row"])), glb.ints(at(&stop["skin"]["corner"])));
    let (share, standoff) =
        (glb.floats(at(&stop["skin"]["share"])), glb.floats(at(&stop["skin"]["standoff"])));
    let backstop = (0..rows.len())
        .map(|k| StopRow {
            row: rows[k] as usize,
            corners: core::array::from_fn(|c| {
                let v = corner[3 * k + c] as usize;
                (
                    vertex[v],
                    vertex_joints[4 * v..4 * v + 4].to_vec(),
                    vertex_weights[4 * v..4 * v + 4].to_vec(),
                )
            }),
            share: [share[3 * k], share[3 * k + 1], share[3 * k + 2]],
            standoff: standoff[k],
        })
        .collect();
    Cloth { pins, skinned, capsules, backstop }
}

/// Turns joint `name` by `angle` about a skew axis, the way a game's animation would: its local rotation.
fn turn(app: &mut bevy::app::App, entity: Entity, rest: Quat, angle: f32) -> Quat {
    let q = rest * Quat::from_axis_angle(Vec3::new(0.3, 0.8, 0.5).normalize(), angle);
    app.world_mut().get_mut::<Transform>(entity).unwrap().rotation = q;
    q
}

#[test]
fn turning_one_joint_at_a_time_moves_the_pins_and_the_skinned_vertices_as_the_gltf_says() {
    let glb = Glb::open("skirt_cape.glb");
    let clothes = [cloth_points(&glb, 0), cloth_points(&glb, 1)];
    assert_eq!((clothes[0].pins.len(), clothes[1].pins.len()), (28, 66), "the fixture's pins");
    assert_eq!(clothes[0].skinned.len(), 57, "the skirt's vertices that are bound to nothing");
    let mut app = app_with("skirt_cape.glb");
    assert!(update_until(&mut app, |app| runtimes(app) == 1), "the scene never got a ClothRuntime");
    for _ in 0..3 {
        app.update();
    }
    let root =
        app.world_mut().query_filtered::<Entity, With<ClothRuntime>>().iter(app.world()).next().unwrap();
    let rest_skin = glb.skinning(&[]);
    // One joint of each kind that the garments hang from: a shoulder (the cape's pins), the spine and a thigh
    // (the skirt's pins and its skinned vertices).
    for name in ["mixamorig:RightShoulder", "mixamorig:Spine", "mixamorig:RightUpLeg", "mixamorig:LeftUpLeg"]
    {
        let node = glb.node_index(name);
        let entity = app
            .world_mut()
            .query::<(Entity, &Name)>()
            .iter(app.world())
            .find(|(_, n)| n.as_str() == name)
            .map(|(e, _)| e)
            .unwrap();
        let rest = glb.rest_rotation(node);
        let mut q = rest;
        for f in 1..=RAMP_FRAMES {
            q = turn(&mut app, entity, rest, TURN_RAD * f as f32 / RAMP_FRAMES as f32);
            app.update();
        }
        let m = glb.skinning(&[(node, q)]);
        let runtime = app.world().get::<ClothRuntime>(root).unwrap();
        assert!(runtime.failure().is_none(), "{name}: {:?}", runtime.failure());
        let mut moved = 0;
        let mut biggest = 0.0_f32;
        for (i, cloth) in clothes.iter().enumerate() {
            let layer = &runtime.stack().layers()[i];
            for (p, rest_p, joints, weights) in &cloth.pins {
                let expected = blend(&m, joints, weights, *rest_p);
                let got = Vec3::from_array(layer.state.x[*p]);
                assert!(
                    got.distance(expected) < SKIN_TOL,
                    "{name}: cloth {i} pin {p} is at {got}, the skin has {expected}"
                );
                let d = expected.distance(blend(&rest_skin, joints, weights, *rest_p));
                biggest = biggest.max(d);
                moved += (d > MIN_MOVE) as usize;
            }
        }
        // The colliders and the backstop surface the pose layer gave the step.
        for (i, cloth) in clothes.iter().enumerate() {
            let pose = runtime.stack().layers()[i].pose();
            for (c, (joint, a, b)) in cloth.capsules.iter().enumerate() {
                for (got, end) in [(pose.capsule_a[c], a), (pose.capsule_b[c], b)] {
                    let expected = m[*joint].transform_point3(*end);
                    let got = Vec3::from_array(got);
                    assert!(
                        got.distance(expected) < SKIN_TOL,
                        "{name}: cloth {i} capsule {c} end is at {got}, the skin has {expected}"
                    );
                    let d = expected.distance(rest_skin[*joint].transform_point3(*end));
                    biggest = biggest.max(d);
                    moved += (d > MIN_MOVE) as usize;
                }
            }
            for stop in &cloth.backstop {
                // The plane over the triangle the skin makes of the row's three vertices, by the matrices `m`.
                let at = |m: &[Mat4]| {
                    plane(
                        stop.corners.clone().map(|(p, joints, weights)| blend(m, &joints, &weights, p)),
                        stop.share,
                        stop.standoff,
                    )
                };
                let (expected, direction) = at(&m);
                let got = Vec3::from_array(pose.backstop_position[stop.row]);
                assert!(
                    got.distance(expected) < SKIN_TOL,
                    "{name}: cloth {i} backstop row {} is at {got}, the skin has {expected}",
                    stop.row
                );
                let got = Vec3::from_array(pose.backstop_normal[stop.row]);
                assert!(
                    got.distance(direction) < SKIN_TOL,
                    "{name}: cloth {i} backstop row {} faces {got}, the skin has {direction}",
                    stop.row
                );
                let d = expected.distance(at(&rest_skin).0);
                biggest = biggest.max(d);
                moved += (d > MIN_MOVE) as usize;
            }
        }
        // The written mesh: every vertex the cloth does not place is where the independent skin puts it.
        let handles: Vec<Handle<Mesh>> = runtime.meshes().cloned().collect();
        for (i, cloth) in clothes.iter().enumerate() {
            let entity = app
                .world_mut()
                .query::<(Entity, &Mesh3d)>()
                .iter(app.world())
                .find(|(_, h)| h.0 == handles[i])
                .map(|(e, _)| e)
                .unwrap();
            let world = *app.world().get::<GlobalTransform>(entity).unwrap();
            let meshes = app.world().resource::<Assets<Mesh>>();
            let Some(VertexAttributeValues::Float32x3(written)) =
                meshes.get(&handles[i]).unwrap().attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!("no positions")
            };
            for (v, bind, joints, weights) in &cloth.skinned {
                let expected = blend(&m, joints, weights, *bind);
                let drawn = world.transform_point(Vec3::from_array(written[*v]));
                assert!(
                    drawn.distance(expected) < SKIN_TOL,
                    "{name}: cloth {i} vertex {v} is drawn at {drawn}, the skin has {expected}"
                );
                let d = expected.distance(blend(&rest_skin, joints, weights, *bind));
                biggest = biggest.max(d);
                moved += (d > MIN_MOVE) as usize;
            }
        }
        assert!(
            moved >= MIN_MOVERS,
            "{name}: the pose moved only {moved} of the checked points (most {biggest}); it proves nothing"
        );
        println!("{name}: {moved} checked points moved by more than {MIN_MOVE}, the most by {biggest}");
        turn(&mut app, entity, rest, 0.0);
        for _ in 0..RAMP_FRAMES {
            app.update();
        }
    }
}
