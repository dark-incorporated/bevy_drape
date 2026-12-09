//! The helper bones of `DARKINC_helper_bones` 1.0 (golem_mcp #280): the formula against the reference's golden file, the
//! reader's refusals, and the plugin on a real `App` with a file that has helper bones and no cloth.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::asset::Assets;
use bevy::ecs::prelude::{Entity, With};
use bevy::math::{Mat4, Quat, Vec3};
use bevy::transform::components::{GlobalTransform, Transform};
use bevy_drape::{
    ClothRuntime, ClothTimestep, HelperCharacter, HelperRejected, HelperRule, HelperRuntime, helper_global,
    helpers,
};
use common::*;
use serde_json::{Value, json};

const GOLDEN: &str = include_str!("golden/helper_bones_golden.json");

/// A row-major 4x4 of 16 numbers, as a glam matrix.
fn matrix(values: &Value) -> Mat4 {
    let v: [f32; 16] = values
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    Mat4::from_cols_array(&v).transpose()
}

#[test]
fn the_formula_in_f32_replays_the_references_golden_file() {
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    assert_eq!(golden["spec"], format!("{} {}", helpers::EXTENSION, helpers::SPEC_VERSION));
    let position_tol = golden["tolerance"]["position_m"].as_f64().unwrap() as f32;
    let rotation_tol = golden["tolerance"]["rotation"].as_f64().unwrap() as f32;
    let binds: Vec<Mat4> = golden["joints"].as_array().unwrap().iter().map(|j| matrix(&j["bind"])).collect();
    let mut worst = 0.0_f32;
    let mut checked = 0;
    for frame in golden["frames"].as_array().unwrap() {
        let globals: Vec<Mat4> = frame["globals"].as_array().unwrap().iter().map(matrix).collect();
        for (h, expected) in
            golden["helpers"].as_array().unwrap().iter().zip(frame["expected"].as_array().unwrap())
        {
            let [a, b] = [0, 1].map(|k| h["drivers"][k].as_u64().unwrap() as usize);
            let pivot: Vec<f32> =
                h["pivot"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
            let got = helper_global(
                globals[a],
                binds[a].inverse(),
                globals[b],
                binds[b].inverse(),
                h["blend"].as_f64().unwrap() as f32,
                Vec3::new(pivot[0], pivot[1], pivot[2]),
            );
            let want = matrix(expected);
            for (column, (g, w)) in got.to_cols_array_2d().iter().zip(want.to_cols_array_2d()).enumerate() {
                let tol = if column == 3 { position_tol } else { rotation_tol };
                for (row, (x, y)) in g.iter().zip(w).enumerate() {
                    if row < 3 {
                        worst = worst.max((x - y).abs());
                        assert!(
                            (x - y).abs() <= tol,
                            "frame {:?} helper {:?} column {column} row {row}: {x} against the reference's {y}",
                            frame["name"],
                            h["name"]
                        );
                    }
                }
            }
            checked += 1;
        }
    }
    assert!(checked >= 20, "the golden file holds {checked} helper frames");
    assert!(
        worst > 0.0,
        "the f32 formula agreed with the f64 reference bit for bit: the comparison is not live"
    );
}

fn body(edit: impl FnOnce(&mut Value)) -> Value {
    let mut value = json!({"specVersion": "1.0", "helpers": [
        {"name": "hb_a", "node": 3, "skin": 0, "drivers": [1, 2], "blend": 0.4, "pivot": [0.3, 0.05, 0.0]}]});
    edit(&mut value);
    value
}

#[test]
fn a_file_that_breaks_the_specification_is_refused_by_rule_and_helper() {
    let ok = helpers::read_value(&body(|_| {}), 5, 1).unwrap();
    assert_eq!(ok.helpers[0].drivers, [1, 2]);
    assert!((ok.helpers[0].blend - 0.4).abs() < 1e-7);
    type Edit = Box<dyn FnOnce(&mut Value)>;
    let cases: [(&str, HelperRule, Edit); 6] = [
        ("specVersion", HelperRule::UnknownSpecVersion, Box::new(|v| v["specVersion"] = json!("0.9"))),
        ("blend", HelperRule::BadNumber, Box::new(|v| v["helpers"][0]["blend"] = json!(1.5))),
        ("drivers", HelperRule::Drivers, Box::new(|v| v["helpers"][0]["drivers"] = json!([2, 2]))),
        ("node", HelperRule::OutOfRange, Box::new(|v| v["helpers"][0]["node"] = json!(9))),
        ("pivot", HelperRule::Malformed, Box::new(|v| v["helpers"][0]["pivot"] = json!([0.0, 0.0]))),
        (
            "duplicate",
            HelperRule::DuplicateNode,
            Box::new(|v| {
                let again = v["helpers"][0].clone();
                v["helpers"].as_array_mut().unwrap().push(again);
            }),
        ),
    ];
    for (what, rule, edit) in cases {
        let e = helpers::read_value(&body(edit), 5, 1).unwrap_err();
        assert_eq!(e.rule, rule, "{what}: {e}");
        assert!(
            e.to_string().contains("hb_a") || e.helper == "file",
            "{what}: the refusal names the helper: {e}"
        );
    }
}

#[test]
fn a_blend_goes_the_short_way_and_two_equal_rotations_do_not_divide_by_nothing() {
    let start = Quat::from_rotation_z(20.0_f32.to_radians());
    // The same rotation as a quaternion's negation of a 250 degree turn: the long way is 230 degrees, the short 130.
    let end = Quat::from_rotation_z(250.0_f32.to_radians());
    let half = helpers::slerp_short(start, end, 0.5);
    let degrees = 2.0 * half.z.atan2(half.w).to_degrees();
    // The short way from 20 to 250 degrees is backwards through 0: to -110 degrees, so half of it is -45.
    assert!((degrees - -45.0).abs() < 1e-3 || (degrees - 315.0).abs() < 1e-3, "{degrees}");
    let same = helpers::slerp_short(start, start, 0.3);
    assert!(same.is_finite() && same.dot(start) > 1.0 - 1e-6);
}

/// A GLB with a Hips, a Shoulder, an Arm and a helper under the Arm, and one triangle skinned to the helper. No cloth.
fn plate_only() -> Vec<u8> {
    fn floats(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    let pivot = [0.3_f32, 0.05, 0.0];
    let translate = |x: f32, y: f32, z: f32| {
        floats(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0])
    };
    let mut bin = floats(&[0.3, 0.0, 0.0, 0.4, 0.0, 0.0, 0.3, 0.1, 0.0]); // 0..36: positions
    bin.extend([3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0]); // 36..48: joints
    bin.extend(floats(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])); // 48..96: weights
    for ibm in [
        translate(0.0, 0.0, 0.0),
        translate(-0.2, 0.0, 0.0),
        translate(-0.3, 0.0, 0.0),
        translate(-0.3, -0.05, 0.0),
    ] {
        bin.extend(ibm); // 96..352: inverse bind matrices
    }
    bin.extend([0, 0, 1, 0, 2, 0, 0, 0]); // 352..360: indices
    let json = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": [helpers::EXTENSION],
        "extensions": {helpers::EXTENSION: {"specVersion": "1.0", "helpers": [
            {"name": "hb_garment_0_pauldrons_LeftArm_lame_0", "node": 3, "skin": 0, "drivers": [1, 2],
             "blend": 0.4, "pivot": pivot}]}},
        "scene": 0,
        "scenes": [{"nodes": [0, 4]}],
        "nodes": [
            {"name": "mixamorig:Hips", "children": [1]},
            {"name": "mixamorig:LeftShoulder", "translation": [0.2, 0.0, 0.0], "children": [2]},
            {"name": "mixamorig:LeftArm", "translation": [0.1, 0.0, 0.0], "children": [3]},
            {"name": "hb_garment_0_pauldrons_LeftArm_lame_0", "translation": [0.0, 0.05, 0.0]},
            {"name": "garment_0_pauldrons", "mesh": 0, "skin": 0}
        ],
        "skins": [{"joints": [0, 1, 2, 3], "inverseBindMatrices": 3, "skeleton": 0}],
        "meshes": [{"name": "garment_0_pauldrons", "primitives": [{
            "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}, "indices": 4}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.3, 0.0, 0.0], "max": [0.4, 0.1, 0.0]},
            {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 4, "type": "MAT4"},
            {"bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 256},
            {"buffer": 0, "byteOffset": 352, "byteLength": 6}
        ],
        "buffers": [{"byteLength": bin.len()}]
    });
    glb_join(&json, &bin)
}

fn world_of(app: &bevy::app::App, entity: Entity) -> Mat4 {
    app.world().get::<GlobalTransform>(entity).unwrap().to_matrix()
}

#[test]
fn a_plate_with_no_cloth_has_its_helper_turn_by_the_blend_of_its_drivers_every_frame() {
    let dir = std::env::temp_dir().join(format!("bevy_drape-helpers-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("plate.glb"), plate_only()).unwrap();
    let mut app = app_in(&dir, "plate.glb", 1, ClothTimestep::Fixed(STEP_S));
    let built = update_until(&mut app, |app| {
        app.world_mut().query_filtered::<Entity, With<HelperRuntime>>().iter(app.world()).count() == 1
    });
    assert!(built, "the helper bones were not built");
    assert_eq!(runtimes(&mut app), 0, "the file has no cloth");
    assert_eq!(app.world_mut().query::<&HelperRejected>().iter(app.world()).count(), 0);
    assert_eq!(app.world_mut().query::<&HelperCharacter>().iter(app.world()).count(), 1);
    let _ = app.world_mut().query::<&ClothRuntime>().iter(app.world()).count();

    let named = |app: &mut bevy::app::App, name: &str| -> Entity {
        app.world_mut()
            .query::<(Entity, &bevy::ecs::name::Name)>()
            .iter(app.world())
            .find(|(_, n)| n.as_str() == name)
            .map(|(e, _)| e)
            .unwrap_or_else(|| panic!("no entity named {name}"))
    };
    let shoulder = named(&mut app, "mixamorig:LeftShoulder");
    let arm = named(&mut app, "mixamorig:LeftArm");
    let helper = named(&mut app, "hb_garment_0_pauldrons_LeftArm_lame_0");
    let (pivot, blend) = (Vec3::new(0.3, 0.05, 0.0), 0.4_f32);
    let ibm_of = |app: &mut bevy::app::App, k: usize| -> Mat4 {
        let assets = app.world().resource::<Assets<bevy::mesh::skinning::SkinnedMeshInverseBindposes>>();
        let (_, set) = assets.iter().next().unwrap();
        set[k]
    };
    let (ibm_shoulder, ibm_arm, ibm_helper) = (ibm_of(&mut app, 1), ibm_of(&mut app, 2), ibm_of(&mut app, 3));
    // Two frames with the shoulder and the arm turned about z by different angles: the helper turns by the blend of
    // the two joints' turns, and the matrix that skins its lame carries the pivot where the skin carries it.
    for (shoulder_deg, arm_deg) in [(30.0_f32, -50.0_f32), (-15.0, 80.0)] {
        app.world_mut().get_mut::<Transform>(shoulder).unwrap().rotation =
            Quat::from_rotation_z(shoulder_deg.to_radians());
        app.world_mut().get_mut::<Transform>(arm).unwrap().rotation =
            Quat::from_rotation_z(arm_deg.to_radians());
        app.update();
        let skin_shoulder = world_of(&app, shoulder) * ibm_shoulder;
        let skin_arm = world_of(&app, arm) * ibm_arm;
        let skin_helper = world_of(&app, helper) * ibm_helper;
        let carried =
            skin_shoulder.transform_point3(pivot) * (1.0 - blend) + skin_arm.transform_point3(pivot) * blend;
        let got = skin_helper.transform_point3(pivot);
        assert!((got - carried).length() < 1e-5, "the pivot is at {got}, the skin carries it to {carried}");
        // The arm's world turn is the shoulder's then the arm's; the helper's is the short-way blend of the two.
        let turn_arm = shoulder_deg + arm_deg;
        let wanted = helpers::slerp_short(
            Quat::from_rotation_z(shoulder_deg.to_radians()),
            Quat::from_rotation_z(turn_arm.to_radians()),
            blend,
        );
        let (_, rotation, _) = world_of(&app, helper).to_scale_rotation_translation();
        assert!(rotation.dot(wanted).abs() > 1.0 - 1e-6, "the helper turned to {rotation}, not to {wanted}");
    }
}
