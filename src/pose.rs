//! The pose: the body-driven inputs of a substep, already in the cloth's model space.
//!
//! The reference's pose layer (skinning the pins, the backstop and the colliders by the joint transforms)
//! produces these at the two ends of a frame; the step interpolates between them. `skin::pose_layer` (the game's, in
//! `f32`) is that layer.
//!
//! A backstop row reads a triangle: the skin's, posed by the pose layer, or an inner cloth's, read
//! by the stack ([`crate::kernel::Kernel`]). [`triangle_plane`] makes the plane of either, one function for both.

use crate::real::Real;
use crate::rig::Rig;
use core::fmt;

/// The pose inputs at one instant. Each array is in the order of the rig's rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Pose<T> {
    /// Where every particle's skinned rest position is now, `N`. A pin's value is its position.
    pub target: Vec<[T; 3]>,
    /// The surface point behind each backstop row, `K`. A row that reads a cloth below holds what the stack puts
    /// there; the pose layer leaves it alone.
    pub backstop_position: Vec<[T; 3]>,
    /// Its normal, `K`. Unit length at a pose (the interpolated one is not exactly).
    pub backstop_normal: Vec<[T; 3]>,
    /// Whether each backstop row is pinched between two parts of the skin that face each other, `K`: its particle is
    /// then put at its `backstop_goal` after the colliders (Baraff, Witkin & Kass 2003, "Untangling cloth", DOI
    /// 10.1145/882262.882357, section 4.2: collision flypapering). The kernel decides it once a window
    /// ([`crate::surface::pinch`]) and writes it at both ends; the step reads the window's end. A row that reads a
    /// cloth below is never pinched.
    pub backstop_pinched: Vec<bool>,
    /// Where a pinched row's particle is put, `K`, interpolated like every other array; zero in a row that is not
    /// pinched.
    pub backstop_goal: Vec<[T; 3]>,
    /// One end of each capsule, `C`.
    pub capsule_a: Vec<[T; 3]>,
    /// The other end, `C`.
    pub capsule_b: Vec<[T; 3]>,
    /// The centre of each sphere, `P`.
    pub sphere_centre: Vec<[T; 3]>,
}

/// The plane over the triangle `a`, `b`, `c`: the point of the triangle at the barycentric weights `share`, moved
/// `standoff` out along the triangle's unit normal (in the winding `a`, `b`, `c`), and that normal. `None` for a
/// triangle of no area, which has no normal.
///
/// This is `golem_blender.dressing.xpbd.pose.triangle_plane`, written in the same order.
#[inline]
pub fn triangle_plane<T: Real>(
    a: [T; 3],
    b: [T; 3],
    c: [T; 3],
    share: [T; 3],
    standoff: T,
) -> Option<([T; 3], [T; 3])> {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let length = ((n[0] * n[0] + n[1] * n[1]) + n[2] * n[2]).sqrt();
    if length > T::ZERO {
        let normal = [n[0] / length, n[1] / length, n[2] / length];
        let point = core::array::from_fn(|k| {
            ((share[0] * a[k] + share[1] * b[k]) + share[2] * c[k]) + standoff * normal[k]
        });
        Some((point, normal))
    } else {
        None
    }
}

/// A pose that does not fit the rig, or a value the step cannot use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoseError {
    /// Which pose array, and what was wrong with it.
    pub detail: String,
}

impl fmt::Display for PoseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pose does not fit the cloth: {}", self.detail)
    }
}

impl std::error::Error for PoseError {}

impl<T: Real> Pose<T> {
    /// A pose with the right number of rows for `rig`, all at the origin, and no row pinched.
    pub fn zeros(rig: &Rig<T>) -> Self {
        let a = rig.arrays();
        let row = |n: usize| vec![[T::ZERO; 3]; n];
        Self {
            target: row(a.rest.len()),
            backstop_position: row(a.backstop_particle.len()),
            backstop_normal: row(a.backstop_particle.len()),
            backstop_pinched: vec![false; a.backstop_particle.len()],
            backstop_goal: row(a.backstop_particle.len()),
            capsule_a: row(a.capsule_radius_m.len()),
            capsule_b: row(a.capsule_radius_m.len()),
            sphere_centre: row(a.sphere_radius_m.len()),
        }
    }

    /// Checks the row counts against `rig`.
    pub fn fits(&self, rig: &Rig<T>) -> Result<(), PoseError> {
        let a = rig.arrays();
        for (name, len, expected) in [
            ("target", self.target.len(), a.rest.len()),
            ("backstop_position", self.backstop_position.len(), a.backstop_particle.len()),
            ("backstop_normal", self.backstop_normal.len(), a.backstop_particle.len()),
            ("backstop_pinched", self.backstop_pinched.len(), a.backstop_particle.len()),
            ("backstop_goal", self.backstop_goal.len(), a.backstop_particle.len()),
            ("capsule_a", self.capsule_a.len(), a.capsule_radius_m.len()),
            ("capsule_b", self.capsule_b.len(), a.capsule_radius_m.len()),
            ("sphere_centre", self.sphere_centre.len(), a.sphere_radius_m.len()),
        ] {
            if len != expected {
                return Err(PoseError { detail: format!("{name} has {len} rows, the cloth has {expected}") });
            }
        }
        Ok(())
    }

    /// The same pose in another float type, every value rounded once.
    pub fn cast<U: Real>(&self) -> Pose<U> {
        let c = |s: &[[T; 3]]| s.iter().map(|r| r.map(|x| U::from_f64(x.to_f64()))).collect::<Vec<[U; 3]>>();
        Pose {
            target: c(&self.target),
            backstop_position: c(&self.backstop_position),
            backstop_normal: c(&self.backstop_normal),
            backstop_pinched: self.backstop_pinched.clone(),
            backstop_goal: c(&self.backstop_goal),
            capsule_a: c(&self.capsule_a),
            capsule_b: c(&self.capsule_b),
            sphere_centre: c(&self.sphere_centre),
        }
    }

    /// `out = a + (b - a) * t`, every component of every array. The caller has checked all three fit the rig.
    pub(crate) fn lerp_into(a: &Self, b: &Self, t: T, out: &mut Self) {
        fn lerp<T: Real>(a: &[[T; 3]], b: &[[T; 3]], t: T, out: &mut [[T; 3]]) {
            for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
                for k in 0..3 {
                    o[k] = a[k] + (b[k] - a[k]) * t;
                }
            }
        }
        lerp(&a.target, &b.target, t, &mut out.target);
        lerp(&a.backstop_position, &b.backstop_position, t, &mut out.backstop_position);
        lerp(&a.backstop_normal, &b.backstop_normal, t, &mut out.backstop_normal);
        out.backstop_pinched.clone_from(&b.backstop_pinched);
        lerp(&a.backstop_goal, &b.backstop_goal, t, &mut out.backstop_goal);
        lerp(&a.capsule_a, &b.capsule_a, t, &mut out.capsule_a);
        lerp(&a.capsule_b, &b.capsule_b, t, &mut out.capsule_b);
        lerp(&a.sphere_centre, &b.sphere_centre, t, &mut out.sphere_centre);
    }
}
