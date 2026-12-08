//! The pose layer: the skinning matrices of a frame in, the step's [`Pose`] out.
//!
//! This is `golem_blender.dressing.xpbd.pose.pose_layer` in `f32`. The body's pose does everything to a cloth
//! here and nothing inside the step: it skins the pinned particles' targets, poses the skin surface the backstop rows
//! read and moves the colliders. Each sum is written out component by component, left to right, in slot order, as the
//! reference writes it (no `dot`, no matrix type, no fused multiply-add), so the value is the same on every CPU.
//!
//! A skinning matrix maps the body's rest model space to the posed one: a point `p` goes to `R p + t`. In a
//! game it is a joint's world matrix times its inverse bind matrix.

use crate::export::{CapsuleSkin, FileCloth, SkinSurface, SphereSkin};
use crate::pose::Pose;
use core::fmt;

/// A skinning matrix, row-major `[R | t]`: three rows of four.
pub type Skinning = [[f32; 4]; 3];

/// A pose the layer cannot make: a skinning matrix holds a NaN or an infinity.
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
/// cloth's rig): the pinned particles' targets and the colliders. `rest` is the rig's rest positions.
///
/// The backstop rows are not set here: a row on the skin reads the nearest triangle of the skin surface to its
/// particle, which depends on where the particle is ([`pose_surface`] poses the surface; `ClothStack` picks), and a
/// row that reads a cloth below reads that cloth. Both are the stack's.
pub fn pose_layer(
    cloth: &FileCloth,
    rest: &[[f32; 3]],
    mats: &[Skinning],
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
    for (i, CapsuleSkin { joint, a, b }) in cloth.capsules.iter().enumerate() {
        out.capsule_a[i] = apply(&mats[*joint as usize], *a, true);
        out.capsule_b[i] = apply(&mats[*joint as usize], *b, true);
    }
    for (i, SphereSkin { joint, centre }) in cloth.spheres.iter().enumerate() {
        out.sphere_centre[i] = apply(&mats[*joint as usize], *centre, true);
    }
    Ok(())
}

/// The skin surface posed by the skinning matrices `mats` of its skin: `out[v]` is vertex `v` carried by its joints,
/// summed in slot order as for a particle. `out` has the surface's vertex count.
pub fn pose_surface(surface: &SkinSurface, mats: &[Skinning], out: &mut [[f32; 3]]) -> Result<(), SkinError> {
    if !mats.iter().flatten().flatten().all(|v| v.is_finite()) {
        return Err(SkinError {
            cloth: "surface".to_owned(),
            detail: "a skinning matrix holds a NaN or an infinity".to_owned(),
        });
    }
    for (v, o) in out.iter_mut().enumerate() {
        *o = blend(mats, surface.joints[v], surface.weights[v], surface.position[v], true);
    }
    Ok(())
}

/// A cloth's ceiling surface (spec 4.3) posed by the skinning matrices `mats` of the cloth's skin, as
/// [`pose_surface`] poses the skin surface. `out` has the ceiling surface's vertex count.
pub fn pose_ceiling(cloth: &FileCloth, mats: &[Skinning], out: &mut [[f32; 3]]) -> Result<(), SkinError> {
    let Some(ceiling) = &cloth.ceiling else { return Ok(()) };
    if !mats.iter().flatten().flatten().all(|v| v.is_finite()) {
        return Err(SkinError {
            cloth: cloth.name.clone(),
            detail: "a skinning matrix holds a NaN or an infinity".to_owned(),
        });
    }
    for (v, o) in out.iter_mut().enumerate() {
        *o = blend(mats, ceiling.joints[v], ceiling.weights[v], ceiling.position[v], true);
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
