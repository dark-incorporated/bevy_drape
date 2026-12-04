//! Replays the skin-pick goldens (`tests/golden/pick_*.json`, `cloth-pick-golden-1`, written by
//! `golem_blender.dressing.xpbd.golden_pick` in `Ladvien/golem_mcp`): the reference's nearest triangle of a posed surface
//! and the plane it gives, against this crate's `surface` in 64-bit (bit for bit) and in 32-bit (the same triangle, the
//! plane within a tolerance).
//!
//! # `f32`: chosen before the first run
//!
//! `F32_PLANE_TOL_M` = 1e-5 m. A plane's point is three products and sums on values up to 0.6 m plus a standoff times a
//! normal that is a few dozen operations from the vertices; a binary32 value on 0.6 m rounds by at most 3.6e-8 m, so
//! the plane is within about 1e-6 m by that estimate, and the tolerance is ten times that. A wrong blend, a flipped
//! winding or a different triangle is millimetres. `F32_NORMAL_TOL` = 1e-5 on a unit normal likewise.
//! The triangle must be **exactly** the reference's: both cases keep every row more than 2e-6 m (a tenth of the
//! quantum) from a quantum boundary, away from where binary32 and binary64 can round to different keys.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy_drape::surface::{Bvh, Posed, Topology, nearest, plane_at};
use serde_json::Value;

const F32_PLANE_TOL_M: f64 = 1.0e-5;
const F32_NORMAL_TOL: f64 = 1.0e-5;

fn read(name: &str) -> Value {
    let text =
        std::fs::read_to_string(format!("{}/tests/golden/{name}.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(doc["format"], "cloth-pick-golden-1");
    assert_eq!(doc["case"], name);
    doc
}

fn floats(v: &Value) -> Vec<f64> {
    let shape: usize = v["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).product();
    let hex = v["hex_f64"].as_str().unwrap();
    assert_eq!(hex.len(), 16 * shape);
    (0..shape).map(|i| f64::from_bits(u64::from_str_radix(&hex[16 * i..16 * i + 16], 16).unwrap())).collect()
}

fn ints(v: &Value) -> Vec<u32> {
    v["u32"].as_array().unwrap().iter().map(|n| u32::try_from(n.as_u64().unwrap()).unwrap()).collect()
}

fn points(v: &Value) -> Vec<[f64; 3]> {
    floats(v).chunks(3).map(|c| [c[0], c[1], c[2]]).collect()
}

struct Case {
    topology: Topology,
    /// `[frames + 1][V]`
    posed: Vec<Vec<[f64; 3]>>,
    /// `[frames][R]`
    x: Vec<Vec<[f64; 3]>>,
    standoff: Vec<f64>,
    face: Vec<Vec<u32>>,
    v: Vec<Vec<f64>>,
    w: Vec<Vec<f64>>,
    planes: [Vec<Vec<[f64; 3]>>; 4],
    quantum: f64,
    area_min: f64,
    /// The first this many triangles are the surface the rows read.
    limit: u32,
    bvh: Bvh,
}

fn per_frame<T: Clone>(all: Vec<T>, frames: usize) -> Vec<Vec<T>> {
    all.chunks(all.len() / frames).map(<[T]>::to_vec).collect()
}

fn load(name: &str) -> Case {
    let doc = read(name);
    let triangles: Vec<[u32; 3]> = ints(&doc["triangles"]).chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    let shape = |key: &str| -> Vec<usize> {
        doc[key]["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect()
    };
    let (instants, vertices) = (shape("posed")[0], shape("posed")[1]);
    let frames = instants - 1;
    let posed = per_frame(points(&doc["posed"]), instants);
    let topology = Topology::new(triangles, vertices);
    let rest: Vec<[f32; 3]> = posed[0].iter().map(|p| p.map(|c| c as f32)).collect();
    let bvh = Bvh::build(&topology, &rest);
    let planes = ["start_point", "start_normal", "end_point", "end_normal"]
        .map(|k| per_frame(points(&doc[k]), frames));
    Case {
        topology,
        posed,
        x: per_frame(points(&doc["x"]), frames),
        standoff: floats(&doc["standoff"]),
        face: per_frame(ints(&doc["face"]), frames),
        v: per_frame(floats(&doc["v"]), frames),
        w: per_frame(floats(&doc["w"]), frames),
        planes,
        quantum: floats(&doc["constants"]["pick_quantum_m"])[0],
        area_min: floats(&doc["constants"]["vertex_normal_min_m2"])[0],
        limit: doc["triangle_limit"].as_u64().unwrap() as u32,
        bvh,
    }
}

const CASES: [&str; 3] = ["pick_sleeve_sweep", "pick_near_ties", "pick_prefix"];

#[test]
fn f64_picks_every_face_and_gives_every_plane_bit_for_bit() {
    for name in CASES {
        let c = load(name);
        let mut posed = Posed::<f64>::new(c.topology.vertex_count(), &c.bvh);
        let mut switches = 0;
        for f in 0..c.x.len() {
            posed.vertices.clone_from(&c.posed[f + 1]);
            posed.refit(&c.topology, &c.bvh).unwrap();
            for r in 0..c.x[f].len() {
                // A hint changes how fast the search is, never what it finds: try none, the answer and a far one.
                let far = (c.face[f][r] + 1) % c.topology.triangles().len() as u32;
                for hint in [None, Some(c.face[f][r]), Some(far)] {
                    let (face, v, w) =
                        nearest(&c.topology, &c.bvh, &posed, c.x[f][r], c.quantum, c.limit, hint).unwrap();
                    assert_eq!(face, c.face[f][r], "{name}: frame {f}, row {r}, hint {hint:?}");
                    assert_eq!(v.to_bits(), c.v[f][r].to_bits(), "{name}: frame {f}, row {r}: v");
                    assert_eq!(w.to_bits(), c.w[f][r].to_bits(), "{name}: frame {f}, row {r}: w");
                }
                if f > 0 && c.face[f][r] != c.face[f - 1][r] {
                    switches += 1;
                }
                for (end, vertices) in [(0, &c.posed[f]), (2, &c.posed[f + 1])] {
                    let (point, normal) = plane_at(
                        &c.topology,
                        vertices,
                        c.face[f][r],
                        c.limit,
                        c.v[f][r],
                        c.w[f][r],
                        c.standoff[r],
                        c.area_min,
                    )
                    .unwrap();
                    for k in 0..3 {
                        assert_eq!(
                            point[k].to_bits(),
                            c.planes[end][f][r][k].to_bits(),
                            "{name}: {f}/{r} point"
                        );
                        assert_eq!(
                            normal[k].to_bits(),
                            c.planes[end + 1][f][r][k].to_bits(),
                            "{name}: {f}/{r} normal"
                        );
                    }
                }
            }
        }
        println!(
            "{name}: {} frames; every face, weight and plane equal bit for bit; {switches} pick switches",
            c.x.len()
        );
        if name == "pick_sleeve_sweep" {
            assert!(switches >= 6, "the sweep must move picks between triangles; it moved {switches}");
        }
    }
}

#[test]
fn f32_picks_the_same_face_and_gives_the_plane_within_its_tolerance() {
    for name in CASES {
        let c = load(name);
        let mut posed = Posed::<f32>::new(c.topology.vertex_count(), &c.bvh);
        let cast = |p: &[f64; 3]| p.map(|x| x as f32);
        let (mut worst_point, mut worst_normal) = (0.0_f64, 0.0_f64);
        for f in 0..c.x.len() {
            posed.vertices = c.posed[f + 1].iter().map(cast).collect();
            posed.refit(&c.topology, &c.bvh).unwrap();
            let start: Vec<[f32; 3]> = c.posed[f].iter().map(cast).collect();
            for r in 0..c.x[f].len() {
                let (face, v, w) =
                    nearest(&c.topology, &c.bvh, &posed, cast(&c.x[f][r]), c.quantum as f32, c.limit, None)
                        .unwrap();
                assert_eq!(face, c.face[f][r], "{name}: frame {f}, row {r}: a different triangle in f32");
                for (end, vertices) in [(0, &start), (2, &posed.vertices)] {
                    let (point, normal) = plane_at(
                        &c.topology,
                        vertices,
                        face,
                        c.limit,
                        v,
                        w,
                        c.standoff[r] as f32,
                        c.area_min as f32,
                    )
                    .unwrap();
                    for k in 0..3 {
                        worst_point = worst_point.max((f64::from(point[k]) - c.planes[end][f][r][k]).abs());
                        worst_normal =
                            worst_normal.max((f64::from(normal[k]) - c.planes[end + 1][f][r][k]).abs());
                    }
                }
            }
        }
        println!("{name}: f32 plane point {worst_point:.3e} m, normal {worst_normal:.3e}");
        assert!(
            worst_point <= F32_PLANE_TOL_M && worst_normal <= F32_NORMAL_TOL,
            "{name}: {worst_point:e} {worst_normal:e}"
        );
    }
}

#[test]
fn the_nearest_of_two_non_adjacent_triangles_inside_the_quantum_is_the_lower_index() {
    let c = load("pick_near_ties");
    // Rows: exactly between the plates, 3 micrometres nearer the low plate, 30 nearer it, 3 and 30 nearer the high.
    // Triangle 0 is the high plate; the plates share no vertex.
    assert_eq!(c.face[0], [0, 0, 1, 0, 0]);
    let [a, b] = [c.topology.triangles()[0], c.topology.triangles()[1]];
    assert!(a.iter().all(|v| !b.contains(v)));
}

#[test]
fn a_surface_with_a_triangle_of_no_area_is_refused_by_name() {
    let c = load("pick_near_ties");
    let mut posed = Posed::<f64>::new(c.topology.vertex_count(), &c.bvh);
    posed.vertices.clone_from(&c.posed[0]);
    posed.vertices[1] = posed.vertices[0];
    let error = posed.refit(&c.topology, &c.bvh).unwrap_err();
    assert_eq!(error.to_string(), "skin surface triangle 0 has collapsed to zero area in a pose");
}
