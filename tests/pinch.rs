//! Replays the pinch golden (`tests/golden/pinch_hip_crease.json`, `cloth-pinch-golden-1`, written by
//! `golem_blender.dressing.xpbd.golden_pick` in `Ladvien/golem_mcp`): which particles a closing hip crease pinches each
//! frame and where each one's flypaper goal is (Baraff, Witkin & Kass 2003, DOI 10.1145/882262.882357, sections 4.2
//! and 4.4), against this crate's `surface::pinch` in 64-bit, bit for bit.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy_drape::surface::{Bvh, PINCH_OPPOSE_COS, PINCH_REACH_M, Posed, Topology, pinch};
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    let n: usize = v["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).product();
    let hex = v["hex_f64"].as_str().unwrap();
    assert_eq!(hex.len(), 16 * n);
    (0..n).map(|i| f64::from_bits(u64::from_str_radix(&hex[16 * i..16 * i + 16], 16).unwrap())).collect()
}

fn ints(v: &Value) -> Vec<u32> {
    v["u32"].as_array().unwrap().iter().map(|n| u32::try_from(n.as_u64().unwrap()).unwrap()).collect()
}

fn points(v: &Value) -> Vec<[f64; 3]> {
    floats(v).chunks(3).map(|c| [c[0], c[1], c[2]]).collect()
}

#[test]
fn f64_pinches_the_same_rows_and_gives_every_goal_bit_for_bit() {
    let path = format!("{}/tests/golden/pinch_hip_crease.json", env!("CARGO_MANIFEST_DIR"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(doc["format"], "cloth-pinch-golden-1");
    assert_eq!(floats(&doc["constants"]["pinch_reach_m"])[0].to_bits(), PINCH_REACH_M.to_bits());
    assert_eq!(floats(&doc["constants"]["pinch_oppose_cos"])[0].to_bits(), PINCH_OPPOSE_COS.to_bits());
    let area_min = floats(&doc["constants"]["vertex_normal_min_m2"])[0];
    let triangles: Vec<[u32; 3]> = ints(&doc["triangles"]).chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    let shape: Vec<usize> =
        doc["posed"]["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
    let (instants, vertices) = (shape[0], shape[1]);
    let posed: Vec<Vec<[f64; 3]>> = points(&doc["posed"]).chunks(vertices).map(<[_]>::to_vec).collect();
    let frames = instants - 1;
    let x: Vec<[f64; 3]> = points(&doc["x"]);
    let rows = x.len() / frames;
    let (pinched, goal) = (ints(&doc["pinched"]), points(&doc["goal"]));
    let limit = doc["triangle_limit"].as_u64().unwrap() as u32;
    let topology = Topology::new(triangles, vertices);
    let rest: Vec<[f32; 3]> = posed[0].iter().map(|p| p.map(|c| c as f32)).collect();
    let bvh = Bvh::build(&topology, &rest);
    let (mut prev, mut next) = (Posed::<f64>::new(vertices, &bvh), Posed::<f64>::new(vertices, &bvh));
    let (mut near, mut count) = (Vec::new(), 0);
    for f in 0..frames {
        prev.vertices.clone_from(&posed[f]);
        prev.refit(&topology, &bvh).unwrap();
        next.vertices.clone_from(&posed[f + 1]);
        next.refit(&topology, &bvh).unwrap();
        for r in 0..rows {
            let got =
                pinch(&topology, &bvh, &prev, &next, x[f * rows + r], limit, area_min, &mut near).unwrap();
            let i = f * rows + r;
            assert_eq!(got.is_some(), pinched[i] == 1, "frame {f}, row {r}");
            if let Some(g) = got {
                count += 1;
                for k in 0..3 {
                    assert_eq!(g[k].to_bits(), goal[i][k].to_bits(), "frame {f}, row {r}, component {k}");
                }
            }
        }
    }
    // The case must exercise the rule: rows pinched, and their goals carried by the moving surfaces.
    assert!(count >= 30, "the crease pinched {count} row-frames");
}
