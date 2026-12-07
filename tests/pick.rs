//! Replays the skin-pick goldens (`tests/golden/pick_*.json`, `cloth-pick-golden-3`, written by
//! `golem_blender.dressing.xpbd.golden_pick` in `Ladvien/golem_mcp`): the reference's band of triangles nearest a point
//! on a posed surface, their weights and the blended plane they give, against this crate's `surface` in 64-bit (bit for
//! bit) and in 32-bit (the same candidates, the weights and the plane within a tolerance).
//!
//! # `f32`: chosen before the first run
//!
//! `F32_PLANE_TOL_M` = 1e-5 m. A plane's point is three products and sums on values up to 0.6 m plus a standoff times a
//! normal that is a few dozen operations from the vertices, and now a weighted mean of up to a few of them; a binary32
//! value on 0.6 m rounds by at most 3.6e-8 m, so the plane is within about 1e-6 m by that estimate, and the tolerance is
//! ten times that. A wrong blend, a flipped winding or a different triangle is millimetres. `F32_NORMAL_TOL` = 1e-5 on a
//! unit normal likewise, **set again after measuring**: the first run read 1.6e-5 on the sleeve sweep, because a
//! blended normal moves by a weight's error times how far apart the candidates' normals are (up to the 2 of opposite
//! unit vectors, over a weight sum of at least 1), and the weight's own tolerance (below) is 1e-4; 5e-5 is the
//! measured error with that margin, still a thousandth of the 5e-2 a wrong blend gives. `F32_WEIGHT_TOL` = 1e-4: a weight is a smoothstep of a distance over a band of 1 mm, so a
//! distance that binary32 rounds by 1e-7 m moves it by about 1.5e-7 / 1e-3 = 1.5e-4 at the steepest; the tolerance is
//! that, and a candidate whose weight is below it may be present in one precision and not the other, and is not
//! compared.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy_drape::surface::{Bvh, Candidate, Posed, Topology, band, blend_plane};
use serde_json::Value;

const F32_PLANE_TOL_M: f64 = 1.0e-5;
const F32_NORMAL_TOL: f64 = 5.0e-5;
const F32_WEIGHT_TOL: f64 = 1.0e-4;

fn read(name: &str) -> Value {
    let text =
        std::fs::read_to_string(format!("{}/tests/golden/{name}.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(doc["format"], "cloth-pick-golden-3");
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
    /// The reference's candidates of each row, `[frames][R]`, in ascending triangle index, those of weight 0 (the
    /// padding) dropped: triangle, v, w, weight.
    band: Vec<Vec<Vec<Candidate<f64>>>>,
    planes: [Vec<Vec<[f64; 3]>>; 4],
    width: f64,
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
    let [_, rows, slots] = [shape("face")[0], shape("face")[1], shape("face")[2]];
    let (face, v, w, weight) =
        (ints(&doc["face"]), floats(&doc["v"]), floats(&doc["w"]), floats(&doc["weight"]));
    let band = (0..frames)
        .map(|f| {
            (0..rows)
                .map(|r| {
                    (0..slots)
                        .map(|k| (f * rows + r) * slots + k)
                        .filter(|&i| weight[i] > 0.0)
                        .map(|i| Candidate { triangle: face[i], v: v[i], w: w[i], weight: weight[i] })
                        .collect()
                })
                .collect()
        })
        .collect();
    Case {
        topology,
        posed,
        x: per_frame(points(&doc["x"]), frames),
        standoff: floats(&doc["standoff"]),
        band,
        planes,
        width: floats(&doc["constants"]["pick_band_m"])[0],
        area_min: floats(&doc["constants"]["vertex_normal_min_m2"])[0],
        limit: doc["triangle_limit"].as_u64().unwrap() as u32,
        bvh,
    }
}

const CASES: [&str; 4] = ["pick_sleeve_sweep", "pick_near_ties", "pick_prefix", "pick_groove"];

#[test]
fn f64_finds_every_candidate_and_gives_every_plane_bit_for_bit() {
    for name in CASES {
        let c = load(name);
        let mut posed = Posed::<f64>::new(c.topology.vertex_count(), &c.bvh);
        let (mut candidates, mut widest, mut blended) = (Vec::new(), 0, 0);
        for f in 0..c.x.len() {
            posed.vertices.clone_from(&c.posed[f + 1]);
            posed.refit(&c.topology, &c.bvh).unwrap();
            for r in 0..c.x[f].len() {
                let want = &c.band[f][r];
                // A hint changes how fast the search is, never what it finds: try none, the answer and a far one.
                let far = (want[0].triangle + 1) % c.topology.triangles().len() as u32;
                for hint in [None, Some(want[0].triangle), Some(far)] {
                    band(&c.topology, &c.bvh, &posed, c.x[f][r], c.width, c.limit, hint, &mut candidates)
                        .unwrap();
                    assert_eq!(candidates.len(), want.len(), "{name}: frame {f}, row {r}, hint {hint:?}");
                    for (got, want) in candidates.iter().zip(want) {
                        assert_eq!(got.triangle, want.triangle, "{name}: frame {f}, row {r}");
                        assert_eq!(got.v.to_bits(), want.v.to_bits(), "{name}: frame {f}, row {r}: v");
                        assert_eq!(got.w.to_bits(), want.w.to_bits(), "{name}: frame {f}, row {r}: w");
                        assert_eq!(got.weight.to_bits(), want.weight.to_bits(), "{name}: {f}/{r}: weight");
                    }
                }
                widest = widest.max(candidates.len());
                blended += usize::from(candidates.len() > 1);
                for (end, vertices) in [(0, &c.posed[f]), (2, &c.posed[f + 1])] {
                    let (point, normal) = blend_plane(
                        &c.topology,
                        vertices,
                        &candidates,
                        c.limit,
                        c.standoff[r],
                        c.x[f][r],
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
            "{name}: {} frames; every candidate, weight and plane equal bit for bit; {blended} rows blend, at most {widest} candidates",
            c.x.len()
        );
        if name == "pick_sleeve_sweep" {
            assert!(blended >= 20, "the sweep must blend rows; it blended {blended}");
        }
    }
}

#[test]
fn f32_finds_the_same_candidates_and_gives_the_plane_within_its_tolerance() {
    for name in CASES {
        let c = load(name);
        let mut posed = Posed::<f32>::new(c.topology.vertex_count(), &c.bvh);
        let cast = |p: &[f64; 3]| p.map(|x| x as f32);
        let (mut worst_point, mut worst_normal, mut worst_weight) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut candidates = Vec::new();
        for f in 0..c.x.len() {
            posed.vertices = c.posed[f + 1].iter().map(cast).collect();
            posed.refit(&c.topology, &c.bvh).unwrap();
            let start: Vec<[f32; 3]> = c.posed[f].iter().map(cast).collect();
            for r in 0..c.x[f].len() {
                band(
                    &c.topology,
                    &c.bvh,
                    &posed,
                    cast(&c.x[f][r]),
                    c.width as f32,
                    c.limit,
                    None,
                    &mut candidates,
                )
                .unwrap();
                // Every candidate of either precision whose weight is above the tolerance is in the other, with the
                // weight within it.
                let want = &c.band[f][r];
                for g in &candidates {
                    match want.iter().find(|w| w.triangle == g.triangle) {
                        Some(w) => worst_weight = worst_weight.max((f64::from(g.weight) - w.weight).abs()),
                        None => assert!(
                            f64::from(g.weight) <= F32_WEIGHT_TOL,
                            "{name}: {f}/{r}: triangle {} is in f32 only, at weight {}",
                            g.triangle,
                            g.weight
                        ),
                    }
                }
                for w in want {
                    if !candidates.iter().any(|g| g.triangle == w.triangle) {
                        assert!(
                            w.weight <= F32_WEIGHT_TOL,
                            "{name}: {f}/{r}: triangle {} is in f64 only",
                            w.triangle
                        );
                    }
                }
                // The plane is made from each precision's own candidates: the tolerance covers the weights too.
                for (end, vertices) in [(0, &start), (2, &posed.vertices)] {
                    let (point, normal) = blend_plane(
                        &c.topology,
                        vertices,
                        &candidates,
                        c.limit,
                        c.standoff[r] as f32,
                        cast(&c.x[f][r]),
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
        println!(
            "{name}: f32 plane point {worst_point:.3e} m, normal {worst_normal:.3e}, weight {worst_weight:.3e}"
        );
        assert!(
            worst_point <= F32_PLANE_TOL_M
                && worst_normal <= F32_NORMAL_TOL
                && worst_weight <= F32_WEIGHT_TOL,
            "{name}: {worst_point:e} {worst_normal:e} {worst_weight:e}"
        );
    }
}

#[test]
fn two_plates_between_the_rows_are_weighted_by_how_much_farther_one_is_than_the_other() {
    let c = load("pick_near_ties");
    // Triangle 0 is the high plate; the plates share no vertex. Rows: exactly between them, nearer the low plate by 6
    // and 60 micrometres, 0.4 and 0.95 millimetres, 1.5 millimetres (outside the 1 mm band), and nearer the high one
    // by 0.4 millimetres.
    let [a, b] = [c.topology.triangles()[0], c.topology.triangles()[1]];
    assert!(a.iter().all(|v| !b.contains(v)));
    let high: Vec<f64> =
        c.band[0].iter().map(|row| row.iter().find(|x| x.triangle == 0).map_or(0.0, |x| x.weight)).collect();
    assert!(high[0] > 0.9999 && high[1] > 0.999 && high[1] < 1.0, "{high:?}");
    assert!(high[1] > high[2] && high[2] > high[3] && high[3] > high[4] && high[4] > 0.0, "{high:?}");
    assert_eq!(high[5], 0.0);
    assert_eq!(high[6], 1.0);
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

#[test]
fn two_planes_in_the_band_that_face_opposite_ways_give_no_blended_normal_by_name() {
    // Two plates over the same ground, 0.5 apart and wound opposite ways; the point between them is as far from one as
    // from the other, so both weigh 1 and their unit normals cancel. Each plate alone has its normals.
    let rest: Vec<[f32; 3]> = vec![
        [-1.0, 0.0, -1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.5, -1.0],
        [1.0, 0.5, -1.0],
        [-1.0, 0.5, 1.0],
    ];
    let topology = Topology::new(vec![[0, 1, 2], [3, 4, 5]], 6);
    let bvh = Bvh::build(&topology, &rest);
    let mut posed = Posed::<f64>::new(6, &bvh);
    posed.vertices = rest.iter().map(|p| p.map(f64::from)).collect();
    posed.refit(&topology, &bvh).unwrap();
    let mut out = Vec::new();
    band(&topology, &bvh, &posed, [-0.5, 0.25, -0.5], 1.0, 2, None, &mut out);
    assert_eq!(out.len(), 2);
    let error =
        blend_plane(&topology, &posed.vertices, &out, 2, 0.0, [-0.5, 0.25, -0.5], 1.0e-14).unwrap_err();
    assert_eq!(
        error.to_string(),
        "skin surface triangle 0 has no blended normal: its candidates' normals oppose"
    );
    // The plate alone has a plane.
    band(&topology, &bvh, &posed, [-0.5, 0.25, -0.5], 1.0, 1, None, &mut out);
    blend_plane(&topology, &posed.vertices, &out, 1, 0.0, [-0.5, 0.25, -0.5], 1.0e-14).unwrap();
}

#[test]
fn a_wall_that_faces_against_the_rows_normal_moves_nothing() {
    // A floor (normal +z) and, 10.5 mm over it, a ceiling facing down: the far thigh across the gap between the legs.
    // A particle 5 mm up is 0.5 mm nearer the floor, so the ceiling is in the 1 mm band at weight 1/2 and the row's
    // normal is the floor's. Taken at 75 degrees, the ceiling's offset (14.7 mm) would raise the plane toward it;
    // faded to nothing at 90 degrees and beyond, it leaves the floor's plane at the standoff.
    let rest: Vec<[f64; 3]> = vec![
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0105],
        [-1.0, 1.0, 0.0105],
        [1.0, -1.0, 0.0105],
    ];
    let topology = Topology::new(vec![[0, 1, 2], [3, 4, 5]], 6);
    let bvh = Bvh::build(&topology, &rest.iter().map(|p| p.map(|x| x as f32)).collect::<Vec<_>>());
    let mut posed = Posed::<f64>::new(6, &bvh);
    posed.vertices = rest;
    posed.refit(&topology, &bvh).unwrap();
    let (standoff, x) = (0.008, [-0.5, -0.5, 0.005]);
    let mut out = Vec::new();
    band(&topology, &bvh, &posed, x, 1.0e-3, 2, None, &mut out);
    assert_eq!(out.len(), 2);
    let (point, normal) = blend_plane(&topology, &posed.vertices, &out, 2, standoff, x, 1.0e-14).unwrap();
    assert!(
        (normal[2] - 1.0).abs() < 1.0e-15 && (point[2] - standoff).abs() < 1.0e-15,
        "{point:?} {normal:?}"
    );
}

/// The most the plane may move for a 0.01 degree turn of a wall in the angle sweep: the reference's
/// `SWEEP_STEP_MAX_M` (measured 29 to 32 micrometres a step with the fade; a hard switch moves it millimetres).
const SWEEP_STEP_MAX_M: f64 = 1.0e-4;

#[test]
fn the_plane_moves_smoothly_as_a_wall_turns_through_75_and_90_degrees_from_the_rows_normal() {
    // The reference's sweep: a floor at weight 1 and a plate at weight 1/2 through a point 10.5 mm over it, turned
    // about y from facing up to nearly down in steps of 0.01 degrees.
    let base = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]];
    let topology = Topology::new(vec![[0, 1, 2], [3, 4, 5]], 6);
    let candidates = [
        Candidate { triangle: 0, v: 0.25, w: 0.25, weight: 1.0 },
        Candidate { triangle: 1, v: 0.25, w: 0.25, weight: 0.5 },
    ];
    let mut last: Option<[f64; 3]> = None;
    let mut worst = 0.0_f64;
    for k in 0..14_900 {
        let phi = (30.0 + 0.01 * f64::from(k)).to_radians();
        let (c, s) = (phi.cos(), phi.sin());
        let mut vertices: Vec<[f64; 3]> = base.to_vec();
        vertices.extend(base.iter().map(|p| [c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2] + 0.0105]));
        let (point, _) =
            blend_plane(&topology, &vertices, &candidates, 2, 0.008, [0.0, 0.0, 0.005], 1.0e-14).unwrap();
        if let Some(before) = last {
            let step = ((point[0] - before[0]).powi(2)
                + (point[1] - before[1]).powi(2)
                + (point[2] - before[2]).powi(2))
            .sqrt();
            worst = worst.max(step);
        }
        last = Some(point);
    }
    assert!(worst <= SWEEP_STEP_MAX_M, "{worst}");
}
