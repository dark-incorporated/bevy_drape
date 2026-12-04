//! The pose layer: the skinning matrices of a frame in, the step's [`Pose`] out.
//!
//! This is `golem_blender.dressing.xpbd.pose.pose_layer` in `f32`. The body's pose does everything to a cloth
//! here and nothing inside the step: it skins the pinned particles' targets, poses the triangles the backstop rows
//! read and moves the colliders. Each sum is written out component by component, left to right, in slot order, as the
//! reference writes it (no `dot`, no matrix type, no fused multiply-add), so the value is the same on every CPU.
//!
//! A skinning matrix maps the body's rest model space to the posed one: a point `p` goes to `R p + t`. In a
//! game it is a joint's world matrix times its inverse bind matrix.

use crate::export::{CapsuleSkin, FileCloth, SphereSkin};
use crate::pose::{Pose, triangle_plane};
use core::fmt;

/// A skinning matrix, row-major `[R | t]`: three rows of four.
pub type Skinning = [[f32; 4]; 3];

/// A pose the layer cannot make: the matrices do not fit the cloth's skin, or a backstop triangle has no area.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkinError {
    /// The cloth.
    pub cloth: String,
    /// What was wrong.
    pub detail: String,
}

impl fmt::Display for SkinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cloth {:?}: {}", self.cloth, self.detail)
    }
}

impl std::error::Error for SkinError {}

/// `R p + t`, or `R p` for a direction.
#[inline]
pub fn apply(m: &Skinning, p: [f32; 3], translate: bool) -> [f32; 3] {
    core::array::from_fn(|row| {
        let value = (m[row][0] * p[0] + m[row][1] * p[1]) + m[row][2] * p[2];
        if translate { value + m[row][3] } else { value }
    })
}

/// Linear blend skinning of one point: `sum_k w_k T_k p`, summed in slot order.
#[inline]
pub fn blend(
    mats: &[Skinning],
    joints: [u16; 4],
    weights: [f32; 4],
    p: [f32; 3],
    translate: bool,
) -> [f32; 3] {
    let mut total = [0.0_f32; 3];
    for slot in 0..4 {
        let moved = apply(&mats[joints[slot] as usize], p, translate);
        for k in 0..3 {
            let term = weights[slot] * moved[k];
            total[k] = if slot == 0 { term } else { total[k] + term };
        }
    }
    total
}

/// The step's inputs for the skinning matrices `mats` of the cloth's skin, written into `out` (which fits the
/// cloth's rig). `rest` is the rig's rest positions.
///
/// A backstop row on the skin reads the triangle its three posed vertices make (`pose::triangle_plane`): the
/// vertices are skinned once each into `surface`, a scratch the caller keeps between frames so that nothing is
/// allocated after the first. The rows that read a cloth below are left as they are.
pub fn pose_layer(
    cloth: &FileCloth,
    rest: &[[f32; 3]],
    mats: &[Skinning],
    surface: &mut Vec<[f32; 3]>,
    out: &mut Pose<f32>,
) -> Result<(), SkinError> {
    let fail = |detail: String| SkinError { cloth: cloth.name.clone(), detail };
    for m in mats {
        if !m.iter().flatten().all(|v| v.is_finite()) {
            return Err(fail("a skinning matrix holds a NaN or an infinity".to_owned()));
        }
    }
    for (i, p) in rest.iter().enumerate() {
        out.target[i] = blend(mats, cloth.pin_joints[i], cloth.pin_weights[i], *p, true);
    }
    if let Some(b) = &cloth.backstop {
        surface.clear();
        surface.extend(
            (0..b.position.len()).map(|v| blend(mats, b.joints[v], b.weights[v], b.position[v], true)),
        );
        for (k, &row) in b.rows.iter().enumerate() {
            let [a, bb, c] = b.corner[k].map(|v| surface[v as usize]);
            let Some((point, normal)) = triangle_plane(a, bb, c, b.share[k], b.standoff[k]) else {
                return Err(fail(format!(
                    "backstop row {row} lies on a triangle that has collapsed to zero area"
                )));
            };
            out.backstop_position[row as usize] = point;
            out.backstop_normal[row as usize] = normal;
        }
    }
    for (i, CapsuleSkin { joint, a, b }) in cloth.capsules.iter().enumerate() {
        out.capsule_a[i] = apply(&mats[*joint as usize], *a, true);
        out.capsule_b[i] = apply(&mats[*joint as usize], *b, true);
    }
    for (i, SphereSkin { joint, centre }) in cloth.spheres.iter().enumerate() {
        out.sphere_centre[i] = apply(&mats[*joint as usize], *centre, true);
    }
    Ok(())
}

/// Skins points by the particles' own pin weights: `points[i]` carried by the matrices as particle `i` is.
pub fn skin_particles(cloth: &FileCloth, points: &[[f32; 3]], mats: &[Skinning]) -> Vec<[f32; 3]> {
    points
        .iter()
        .enumerate()
        .map(|(i, p)| blend(mats, cloth.pin_joints[i], cloth.pin_weights[i], *p, true))
        .collect()
}
