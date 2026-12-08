//! The pose layer and the skin pick on the fixtures: the skinning of the pins and the colliders, the planes a skin row
//! reads (against a brute-force nearest triangle written here with glam, apart from the crate), and the stack that
//! steps a cape over a skirt.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::gltf::gltf::Gltf;
use bevy::math::{DVec3, Mat4, Quat, Vec3};
use bevy_drape::export::{ClothFile, SkinSurface};
use bevy_drape::skin::{Skinning, pose_layer};
use bevy_drape::{ClothStack, Pose, Rig};
use common::*;

fn fixture(name: &str) -> ClothFile {
    let bytes = std::fs::read(fixtures().join(name)).unwrap();
    bevy_drape::export::read(&Gltf::from_slice_without_validation(&bytes).unwrap()).unwrap().unwrap()
}

const JOINTS: usize = 22;
/// The planes the stack made against the brute-force ones, file units: the surface is posed in f32 by both, the
/// brute force finds the band and makes the plane in f64, so what is left is f32 rounding of values up to 2 on edges of
/// a centimetre, and of the weights (a band's weight moves by 1.5e-4 per 1e-7 of distance rounding at the steepest, and
/// the planes it blends differ by up to a normal's width). Measured 3e-6 on points and 2.6e-5 on normals before the
/// planes were blended, 1.6e-4 on normals after; **set after measuring**, 5e-4.
const PLANE_TOL: f32 = 5.0e-4;
const IDENTITY: Skinning = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// A quarter turn about +y then a move: `p -> (z, y, -x) + t`.
fn quarter_turn(t: [f32; 3]) -> Skinning {
    [[0.0, 0.0, 1.0, t[0]], [0.0, 1.0, 0.0, t[1]], [-1.0, 0.0, 0.0, t[2]]]
}

fn near(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

/// Joint `j`'s matrix in a pose that bends the body: odd joints turn by a few degrees about a skew axis and move a
/// little, even joints stay, so that the skin is not rigid and the pick has something to follow.
fn bent(joint: usize) -> Skinning {
    if joint.is_multiple_of(2) {
        return IDENTITY;
    }
    let turn = Mat4::from_translation(Vec3::new(0.01, -0.02, 0.015))
        * Mat4::from_quat(Quat::from_axis_angle(
            Vec3::new(0.3, 0.8, 0.5).normalize(),
            0.12 * joint as f32 / 3.0,
        ));
    let c = turn.to_cols_array_2d();
    core::array::from_fn(|r| core::array::from_fn(|k| c[k][r]))
}

fn blend_by(mats: &[Skinning], joints: [u16; 4], weights: [f32; 4], p: [f32; 3]) -> Vec3 {
    let mut total = Vec3::ZERO;
    for slot in 0..4 {
        let m = &mats[joints[slot] as usize];
        let moved = Vec3::new(
            m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
            m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
            m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
        );
        total += moved * weights[slot];
    }
    total
}

fn pose_surface_by(surface: &SkinSurface, mats: &[Skinning]) -> Vec<Vec3> {
    (0..surface.position.len())
        .map(|v| blend_by(mats, surface.joints[v], surface.weights[v], surface.position[v]))
        .collect()
}

/// The closest point of triangle `abc` to `p`, in f64: the interior projection if it falls inside, else the nearest of
/// the three segments. (Not the crate's region method.)
fn closest_point(p: DVec3, [a, b, c]: [DVec3; 3]) -> DVec3 {
    let n = (b - a).cross(c - a);
    let q = p - n * ((p - a).dot(n) / n.dot(n));
    let inside = (b - a).cross(q - a).dot(n) >= 0.0
        && (c - b).cross(q - b).dot(n) >= 0.0
        && (a - c).cross(q - c).dot(n) >= 0.0;
    if inside {
        return q;
    }
    let on = |s: DVec3, e: DVec3| s + (e - s) * ((p - s).dot(e - s) / (e - s).dot(e - s)).clamp(0.0, 1.0);
    [on(a, b), on(b, c), on(c, a)].into_iter().min_by(|x, y| x.distance(p).total_cmp(&y.distance(p))).unwrap()
}

/// The plane a skin row with the particle at `x` reads on the surface `end` (the first `limit` triangles of
/// `surface.triangles`), made on `at` for its point and normal, by brute force in f64 apart from the crate: the distance
/// to every triangle, the candidates within `pick_band` of the nearest with their smoothstep weights, each one's Phong
/// normal from the area-weighted vertex normals and point moved `standoff` out, the weighted mean of the normals, and
/// the weighted mean of the points moved along it onto the groove offset (`m + max(0, max w (d - m))` over each
/// candidate's offset `d` where the line from `x` along the normal meets its plane, the cosine held at least cos 75
/// degrees, each weighted by its share: its weight faded from full at 75 degrees to 0 at 90). Returns the plane and the nearest distance.
fn brute_plane(
    surface: &SkinSurface,
    end: &[Vec3],
    at: &[Vec3],
    x: [f32; 3],
    standoff: f32,
    limit: usize,
) -> ((Vec3, Vec3), f64) {
    let d = |v: Vec3| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
    let p = d(Vec3::from_array(x));
    let triangle = |pose: &[Vec3], t: usize| surface.triangles[t].map(|i| d(pose[i as usize]));
    let distances: Vec<f64> = (0..limit).map(|t| closest_point(p, triangle(end, t)).distance(p)).collect();
    let nearest = distances.iter().copied().fold(f64::INFINITY, f64::min);
    let band = f64::from(surface.pick_band);
    let (mut point, mut direction, mut total) = (DVec3::ZERO, DVec3::ZERO, 0.0);
    let mut walls = Vec::new();
    for (t, &distance) in distances.iter().enumerate() {
        let s = (1.0 - (distance - nearest) / band).clamp(0.0, 1.0);
        let weight = s * s * (3.0 - 2.0 * s);
        if weight <= 0.0 {
            continue;
        }
        let [a, b, c] = triangle(end, t);
        // Barycentric weights of the closest point in the triangle.
        let q = closest_point(p, [a, b, c]);
        let (e1, e2, e) = (b - a, c - a, q - a);
        let (d11, d12, d22, de1, de2) = (e1.dot(e1), e1.dot(e2), e2.dot(e2), e.dot(e1), e.dot(e2));
        let den = d11 * d22 - d12 * d12;
        let (v, w) = ((d22 * de1 - d12 * de2) / den, (d11 * de2 - d12 * de1) / den);
        let u = 1.0 - v - w;
        let vertex_normal = |pose: &[Vec3], vertex: u32| {
            let mut sum = DVec3::ZERO;
            for (t, corners) in surface.triangles.iter().enumerate().take(limit) {
                if corners.contains(&vertex) {
                    let [a, b, c] = triangle(pose, t);
                    sum += (b - a).cross(c - a);
                }
            }
            sum.normalize()
        };
        let [a, b, c] = triangle(at, t);
        let corners = surface.triangles[t];
        let blend = vertex_normal(at, corners[0]) * u
            + vertex_normal(at, corners[1]) * v
            + vertex_normal(at, corners[2]) * w;
        let normal = blend.normalize();
        let at_point = a * u + b * v + c * w + normal * f64::from(standoff);
        point += at_point * weight;
        direction += normal * weight;
        total += weight;
        walls.push((weight, at_point, normal));
    }
    let (point, normal) = (point / total, (direction / total).normalize());
    let least = 75.0_f64.to_radians().cos();
    let offsets: Vec<(f64, f64)> = walls
        .iter()
        .map(|&(weight, on, n)| {
            let c = n.dot(normal);
            let t = (c / least).clamp(0.0, 1.0);
            (weight * t * t * (3.0 - 2.0 * t), normal.dot(p) - n.dot(p - on) / c.max(least))
        })
        .collect();
    let shares: f64 = offsets.iter().map(|(u, _)| u).sum();
    let mean = offsets.iter().map(|(u, d)| u * d).sum::<f64>() / shares;
    let offset = mean + offsets.iter().map(|(u, d)| u * (d - mean)).fold(0.0, f64::max);
    let point = point + normal * (offset - normal.dot(point));
    (
        (
            Vec3::new(point.x as f32, point.y as f32, point.z as f32),
            Vec3::new(normal.x as f32, normal.y as f32, normal.z as f32),
        ),
        nearest,
    )
}

#[test]
fn the_rest_pose_leaves_the_pins_and_colliders_where_they_were() {
    let cloth = fixture("cape.glb").cloths.remove(0);
    let rig = Rig::new(cloth.rig.clone()).unwrap();
    let mut pose = Pose::zeros(&rig);
    pose_layer(&cloth, &rig.arrays().rest, &[IDENTITY; JOINTS], &mut pose).unwrap();
    // Skin weights sum to 1 to a few ulps: the blend of identity matrices is the point.
    for (target, rest) in pose.target.iter().zip(&rig.arrays().rest) {
        assert!(near(*target, *rest, 1.0e-6), "{target:?} vs {rest:?}");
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
fn a_rigid_motion_of_every_joint_moves_the_pins_and_colliders_the_same_way() {
    let cloth = fixture("cape.glb").cloths.remove(0);
    let rig = Rig::new(cloth.rig.clone()).unwrap();
    let t = [0.5, -0.25, 2.0];
    let m = quarter_turn(t);
    let mut pose = Pose::zeros(&rig);
    pose_layer(&cloth, &rig.arrays().rest, &[m; JOINTS], &mut pose).unwrap();
    let moved = |p: [f32; 3]| [p[2] + t[0], p[1] + t[1], -p[0] + t[2]];
    for (target, rest) in pose.target.iter().zip(&rig.arrays().rest) {
        assert!(near(*target, moved(*rest), 1.0e-5));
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
    assert!(pose_layer(&cloth, &rig.arrays().rest, &mats, &mut pose).is_err());
}

/// One window of `name`'s stack from the identity pose to `mats`, and the planes its skin rows read against the brute
/// force: the band of triangles nearest on the surface posed by `mats` to the particle where it was at the window's start, the
/// start plane on the identity-posed surface, the end plane on the other. Returns how many rows picked a triangle other
/// than the one nearest at rest (the pick followed the body).
fn planes_follow_the_surface(name: &str, mats: [Skinning; JOINTS]) -> (usize, usize) {
    let file = fixture(name);
    let surface = file.surface.clone().unwrap();
    let still = [IDENTITY; JOINTS];
    let mut stack = ClothStack::new(file.cloths.clone(), file.surface.clone()).unwrap();
    let layers = file.cloths.len();
    let rest_lists: Vec<&[Skinning]> = vec![&still; layers];
    let moved_lists: Vec<&[Skinning]> = vec![&mats; layers];
    let joints = vec![JOINTS; layers];
    stack.place(&rest_lists, &joints).unwrap();
    let before: Vec<Vec<[f32; 3]>> = stack.layers().iter().map(|l| l.state.x.clone()).collect();
    stack.step(&moved_lists, &joints, 8).unwrap();
    let (start_surface, end_surface) = (pose_surface_by(&surface, &still), pose_surface_by(&surface, &mats));
    let mut checked = 0;
    let mut followed = 0;
    for (i, layer) in stack.layers().iter().enumerate() {
        let Some(b) = &layer.cloth.backstop else { continue };
        let (start, end) = layer.window();
        let limit = b.surface_triangles as usize;
        // Every 5th row: the brute force scans every triangle.
        for k in (0..b.rows.len()).step_by(5) {
            let row = b.rows[k] as usize;
            let particle = layer.rig().arrays().backstop_particle[row] as usize;
            let x = before[i][particle];
            let (want_end, d_end) =
                brute_plane(&surface, &end_surface, &end_surface, x, b.standoff[k], limit);
            let (want_start, d_start) =
                brute_plane(&surface, &end_surface, &start_surface, x, b.standoff[k], limit);
            assert_eq!(d_end.to_bits(), d_start.to_bits());
            let got_end =
                (Vec3::from_array(end.backstop_position[row]), Vec3::from_array(end.backstop_normal[row]));
            let got_start = (
                Vec3::from_array(start.backstop_position[row]),
                Vec3::from_array(start.backstop_normal[row]),
            );
            for (got, want, which) in [(got_end, want_end, "end"), (got_start, want_start, "start")] {
                assert!(
                    got.0.distance(want.0) < PLANE_TOL && got.1.distance(want.1) < PLANE_TOL,
                    "{name}: cloth {i} row {row}: the {which} plane is {got:?}, the brute force has {want:?}"
                );
            }
            checked += 1;
            let (at_rest, _) = brute_plane(&surface, &start_surface, &start_surface, x, b.standoff[k], limit);
            followed += (at_rest.0.distance(want_end.0) > 5.0e-3) as usize;
        }
    }
    (checked, followed)
}

#[test]
fn a_skin_row_reads_the_band_of_triangles_nearest_on_the_surface_posed_at_the_windows_end() {
    for name in ["cape.glb", "skirt_cape.glb", "traveller.glb"] {
        let (checked, followed) = planes_follow_the_surface(name, core::array::from_fn(bent));
        println!(
            "{name}: {checked} rows checked against the brute force, {followed} of them moved by the body"
        );
        assert!(checked >= 20, "{name}: only {checked} rows checked");
        assert!(followed >= 5, "{name}: the bend moved only {followed} rows' planes; it proves nothing");
    }
    // A rigid motion too: every row's plane is the rest plane's of the triangle nearest the moved surface.
    let (checked, _) = planes_follow_the_surface("cape.glb", [quarter_turn([0.5, -0.25, 2.0]); JOINTS]);
    assert!(checked >= 20);
}

/// The pinch rule in f64, written here from its statement apart from the crate: surfaces that face each other
/// (`nb . nc < 0`) and leave less room along `nb - nc` than both standoffs keep `room / (sb + sc)` of them, clamped to
/// `[0, 1]`; any other row keeps all of them.
fn brute_share((qb, nb): (Vec3, Vec3), sb: f32, (qc, nc): (Vec3, Vec3), sc: f32) -> f32 {
    let d = |v: Vec3| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
    let (qb, nb, qc, nc) = (d(qb), d(nb), d(qc), d(nc));
    let need = f64::from(sb) + f64::from(sc);
    let axis = nb - nc;
    let room = axis.dot(qc - qb) / axis.length();
    if nb.dot(nc) >= 0.0 || room >= need || need <= 0.0 {
        return 1.0;
    }
    (room / need).clamp(0.0, 1.0) as f32
}

#[test]
fn a_ceiling_row_reads_the_band_of_the_layer_over_it_and_shares_the_room_with_the_backstop() {
    // A shell 1 cm outside the cape fixture's skin surface, every free particle a ceiling row 5 mm inside it: the cape's
    // skin rows stand 5.5 mm off the skin, so the two standoffs ask for more than the 1 cm between the surfaces and the
    // pinch rule shares the room (about 0.95 of each where the body is flat, other shares where it folds).
    let bytes = with_ceiling("cape.glb", 0.01, 0.005);
    let file =
        bevy_drape::export::read(&Gltf::from_slice_without_validation(&bytes).unwrap()).unwrap().unwrap();
    let surface = file.surface.clone().unwrap();
    let cloth = &file.cloths[0];
    let shell = cloth.ceiling.clone().unwrap();
    // The ceiling picks with the skin surface's band and area.
    let roof = SkinSurface {
        position: shell.position,
        joints: shell.joints,
        weights: shell.weights,
        triangles: shell.triangles,
        ..surface.clone()
    };
    let still = [IDENTITY; JOINTS];
    let mats: [Skinning; JOINTS] = core::array::from_fn(bent);
    let mut stack = ClothStack::new(file.cloths.clone(), file.surface.clone()).unwrap();
    let (rest_list, moved_list): ([&[Skinning]; 1], [&[Skinning]; 1]) = ([&still], [&mats]);
    stack.place(&rest_list, &[JOINTS]).unwrap();
    let before = stack.layers()[0].state.x.clone();
    stack.step(&moved_list, &[JOINTS], 8).unwrap();
    let layer = &stack.layers()[0];
    let (start, end) = layer.window();
    let arrays = layer.rig().arrays();
    let b = cloth.backstop.as_ref().unwrap();
    let limit = b.surface_triangles as usize;
    let skin = [pose_surface_by(&surface, &still), pose_surface_by(&surface, &mats)];
    let over = [pose_surface_by(&roof, &still), pose_surface_by(&roof, &mats)];
    let (mut checked, mut pinched) = (0, 0);
    // Every 5th row: the brute force scans every triangle.
    for j in (0..arrays.ceiling_particle.len()).step_by(5) {
        let particle = arrays.ceiling_particle[j];
        let row = arrays.backstop_particle.iter().position(|&p| p == particle).unwrap();
        let k = b.rows.iter().position(|&r| r as usize == row).unwrap();
        let (x, sb, sc) = (before[particle as usize], b.standoff[k], arrays.ceiling_standoff_m[j]);
        for (at, got, which) in [(0, start, "start"), (1, end, "end")] {
            // Both picked on the surfaces at the window's end, planed on the surfaces at `at`.
            let plane_b = |s: f32| brute_plane(&surface, &skin[1], &skin[at], x, s, limit).0;
            let plane_c = |s: f32| brute_plane(&roof, &over[1], &over[at], x, s, roof.triangles.len()).0;
            let share = brute_share(plane_b(0.0), sb, plane_c(0.0), sc);
            let want = [plane_b(sb * share), plane_c(sc * share)];
            let got = [
                (Vec3::from_array(got.backstop_position[row]), Vec3::from_array(got.backstop_normal[row])),
                (Vec3::from_array(got.ceiling_position[j]), Vec3::from_array(got.ceiling_normal[j])),
            ];
            for (kind, (got, want)) in ["backstop", "ceiling"].into_iter().zip(got.into_iter().zip(want)) {
                assert!(
                    got.0.distance(want.0) < PLANE_TOL && got.1.distance(want.1) < PLANE_TOL,
                    "ceiling row {j} (particle {particle}): the {which} {kind} plane is {got:?}, the brute force has \
                     {want:?} (share {share})"
                );
            }
            pinched += usize::from(at == 1 && share < 1.0);
        }
        checked += 1;
    }
    println!("{checked} ceiling rows checked against the brute force, {pinched} of them pinched");
    assert!(checked >= 20, "only {checked} rows checked");
    assert!(pinched >= 1, "no row was pinched: the pinch rule went untested");
    assert!(layer.ceiling_report().pinched > 0);
}

#[test]
fn a_surface_triangle_that_has_no_area_in_a_pose_is_refused_by_name() {
    let mut file = fixture("cape.glb");
    let surface = file.surface.as_mut().unwrap();
    surface.triangles[0] = [surface.triangles[0][0]; 3];
    let mut stack = ClothStack::new(file.cloths.clone(), file.surface.clone()).unwrap();
    let error = stack.place(&[&[IDENTITY; JOINTS]], &[JOINTS]).unwrap_err();
    assert!(error.to_string().contains("triangle 0 has collapsed to zero area"), "{error}");
}

#[test]
fn a_cloth_that_reads_the_skin_needs_the_surface() {
    let file = fixture("cape.glb");
    let error = ClothStack::new(file.cloths, None).unwrap_err();
    assert!(error.to_string().contains("skin surface"), "{error}");
}

#[test]
fn a_stack_steps_the_same_bits_every_time() {
    let file = fixture("skirt_cape.glb");
    let mats = core::array::from_fn::<Skinning, JOINTS, _>(bent);
    let still = [IDENTITY; JOINTS];
    let run = || {
        let mut stack = ClothStack::new(file.cloths.clone(), file.surface.clone()).unwrap();
        let both: [&[Skinning]; 2] = [&still, &still];
        stack.place(&both, &[JOINTS, JOINTS]).unwrap();
        let moved: [&[Skinning]; 2] = [&mats, &mats];
        for _ in 0..30 {
            stack.step(&moved, &[JOINTS, JOINTS], 8).unwrap();
        }
        stack.layers().iter().map(|l| l.state.x.clone()).collect::<Vec<_>>()
    };
    let (a, b) = (run(), run());
    assert_eq!(a, b);
    assert!(a.iter().flatten().flatten().all(|v| v.is_finite()));
}

/// Cuts the rows of `cloth` that read a cloth below: each becomes a skin row (with the standoff of the nearest of the
/// cloth's own skin rows by rest position of their particles), so that the cloth keeps a surface where it read another cloth.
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
    let mut stack = ClothStack::new(cloths, file.surface.clone()).unwrap();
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

use bevy::asset::Assets;
use bevy::ecs::name::Name;
use bevy::ecs::prelude::{Entity, With};
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::mesh::{Mesh, Mesh3d};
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

/// The skin surface of the file, read from the GLB by hand: each vertex's bind-pose position, joints and weights, and
/// the triangles.
struct Surface {
    vertices: Vec<(Vec3, Vec<u32>, Vec<f32>)>,
    triangles: Vec<[usize; 3]>,
}

/// One cloth's points the pose layer places or the CPU skins: the pins, and the vertices bound to nothing.
struct Cloth {
    /// Pin particle, its rest position, joints and weights.
    pins: Vec<(usize, Vec3, Vec<u32>, Vec<f32>)>,
    /// Vertex, its bind-pose position, joints and weights.
    skinned: Vec<(usize, Vec3, Vec<u32>, Vec<f32>)>,
    /// Capsule joint (a slot of the skin) and its two end points.
    capsules: Vec<(usize, Vec3, Vec3)>,
    /// The backstop rows the body carries (the ones that read no other cloth) and each one's standoff.
    stops: Vec<(usize, f32)>,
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
    let skin = &ext["backstop"]["skin"];
    let (rows, standoff) = (glb.ints(at(&skin["row"])), glb.floats(at(&skin["standoff"])));
    let stops = (0..rows.len()).map(|k| (rows[k] as usize, standoff[k])).collect();
    Cloth { pins, skinned, capsules, stops }
}

fn surface_points(glb: &Glb) -> Surface {
    let described = &glb.json["extensions"]["DARKINC_xpbd_cloth"]["surface"];
    let at = |key: &str| described[key].as_u64().unwrap() as usize;
    let (position, joints, weights) =
        (glb.floats(at("position")), glb.ints(at("joints")), glb.floats(at("weights")));
    let vertices = (0..position.len() / 3)
        .map(|v| {
            (
                Vec3::new(position[3 * v], position[3 * v + 1], position[3 * v + 2]),
                joints[4 * v..4 * v + 4].to_vec(),
                weights[4 * v..4 * v + 4].to_vec(),
            )
        })
        .collect();
    let triangles =
        glb.ints(at("triangles")).chunks(3).map(|c| [c[0] as usize, c[1] as usize, c[2] as usize]).collect();
    Surface { vertices, triangles }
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
    let surface = surface_points(&glb);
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
    let mut garment_query = app.world_mut().query::<(&SkinnedMesh, &Mesh3d)>();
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
            // A skin row's plane is near the skin: its point less the standoff along its normal is within twice the
            // standoff of a triangle of the independently posed surface (a row between two sheets of the skin in the
            // band, a skirt's between the thighs, has the mean of two planes: 0.5 standoffs off, measured; a plane that
            // is not on the skin is several), and the normal is a unit vector.
            let (_, end) = runtime.stack().layers()[i].window();
            for &(row, standoff) in cloth.stops.iter().step_by(6) {
                let normal = Vec3::from_array(end.backstop_normal[row]);
                assert!(
                    (normal.length() - 1.0).abs() < 1.0e-4,
                    "{name}: cloth {i} row {row}: normal {normal}"
                );
                let on_skin = Vec3::from_array(end.backstop_position[row]) - normal * standoff;
                let nearest = surface
                    .triangles
                    .iter()
                    .map(|t| {
                        let corner = |k: usize| {
                            let (p, joints, weights) = &surface.vertices[t[k]];
                            let v = blend(&m, joints, weights, *p);
                            DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z))
                        };
                        let p = DVec3::new(f64::from(on_skin.x), f64::from(on_skin.y), f64::from(on_skin.z));
                        closest_point(p, [corner(0), corner(1), corner(2)]).distance(p)
                    })
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    nearest < 2.0 * f64::from(standoff),
                    "{name}: cloth {i} row {row}: its plane is {nearest} from the skin the glTF gives, the standoff is {standoff}"
                );
            }
        }
        // The drawn mesh: every vertex the cloth does not place is drawn by Bevy's skin (each joint's
        // `GlobalTransform` times its inverse bind matrix, the shader's matrices) where the independent skin puts it.
        let garments: Vec<(SkinnedMesh, usize)> = garment_query
            .iter(app.world())
            .map(|(s, m)| {
                let meshes = app.world().resource::<Assets<Mesh>>();
                (s.clone(), meshes.get(&m.0).unwrap().count_vertices())
            })
            .collect();
        for (i, cloth) in clothes.iter().enumerate() {
            let vertices = runtime.stack().layers()[i].cloth.binding.particle.len();
            let (skin, _) =
                garments.iter().find(|(_, n)| *n == vertices).expect("the garment's skinned mesh");
            let ibm = app
                .world()
                .resource::<Assets<SkinnedMeshInverseBindposes>>()
                .get(&skin.inverse_bindposes)
                .unwrap();
            let drawing: Vec<Mat4> = skin
                .joints
                .iter()
                .zip(ibm.iter())
                .map(|(j, ibm)| app.world().get::<GlobalTransform>(*j).unwrap().to_matrix() * *ibm)
                .collect();
            for (v, bind, joints, weights) in &cloth.skinned {
                let expected = blend(&m, joints, weights, *bind);
                let drawn = blend(&drawing, joints, weights, *bind);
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
