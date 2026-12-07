//! The garment bones of `DARKINC_xpbd_cloth` 4.0: each bone's skinning matrix, made from the cloth's particles.
//!
//! A simulated garment's render mesh is skinned to bones that stand on its cloth's particles; the file's `bones` block
//! names, for each bone, the particle that places it and a stencil of particles its rotation is fitted to. After every
//! frame's substeps a game sets each bone `g` from the particles `x`:
//!
//! 1. its position is its particle's, `p = x[particle[g]]`;
//! 2. its rotation `R` is the best rigid fit of its stencil (shape matching; Bender, Koschier, Charrier and Weber 2014,
//!    DOI 10.1111/cgf.12346, p. 10): with `M = sum_k (x[s_k] - p) r_k^T` and `M = U S V^T`,
//!    `R = U diag(1, 1, det(U V^T)) V^T`, a rotation and never a reflection;
//! 3. its skinning matrix (world times inverse bind) is `[R | p - R b]`, `b` its bind position: the translation of the
//!    inverse of its inverse bind matrix.
//!
//! `R` is the rotation that maximises `trace(R^T M)` over proper rotations, which is what the singular value
//! decomposition with its determinant fix gives. This module finds it without one, as the unit quaternion of the
//! largest eigenvalue of Horn's symmetric 4 x 4 matrix of `M` (Horn 1987, "Closed-form solution of absolute orientation
//! using unit quaternions", DOI 10.1364/JOSAA.4.000629, section 4): a quaternion is a proper rotation by construction,
//! and a symmetric eigenproblem has the cyclic Jacobi method, which needs no pivoting and no branches on the data's
//! shape. The sums and the solve are in `f64`; the matrix is handed back in `f32`.
//!
//! The module has no engine in it: the runtime calls [`GarmentBones::skinning`] for every bone each frame, and a test
//! or a tool can call it on any particles.

/// The most particles a bone's stencil holds, its own excluded: `STENCIL_MAX` in `golem_mcp`'s `cloth_export.py`.
/// The file holds this many stencil rows a bone, padded past its count.
pub const STENCIL_MAX: usize = 24;
/// The fewest: a rotation needs two offsets that span a plane (`STENCIL_MIN` in `cloth_export.py`).
pub const STENCIL_MIN: usize = 2;
/// A stencil row past the bone's count: `0xFFFFFFFF`.
pub const NO_PARTICLE: u32 = u32::MAX;

/// Sweeps of the cyclic Jacobi method at most. Chosen: it converges quadratically, and a 4 x 4 matrix reaches `f64`
/// rounding in 5 to 6 sweeps (Golub and Van Loan, *Matrix Computations*, 4th ed., 8.5.3); 16 leaves room for a nearly
/// degenerate one and bounds the work.
const JACOBI_SWEEPS_MAX: usize = 16;

/// A skinning matrix, row-major `[R | t]`: three rows of four, as [`crate::skin::Skinning`] in the runtime.
pub type BoneSkinning = [[f32; 4]; 3];

/// A cloth's garment bones, as the file holds them: `G` bones and [`STENCIL_MAX`] stencil rows a bone.
#[derive(Debug, Clone, PartialEq)]
pub struct GarmentBones {
    /// Each bone's glTF node, `G`.
    pub node: Vec<u32>,
    /// Each bone's slot in the cloth's skin (the index of its node in the skin's `joints`), `G`. The reader finds it.
    pub slot: Vec<u32>,
    /// The particle that places each bone, `G`.
    pub particle: Vec<u32>,
    /// How many of each bone's stencil rows are particles, [`STENCIL_MIN`] to [`STENCIL_MAX`], `G`.
    pub stencil_count: Vec<u32>,
    /// The stencil's particles, [`STENCIL_MAX`] rows a bone, [`NO_PARTICLE`] past its count, `24 G`.
    pub stencil: Vec<u32>,
    /// Each stencil particle's offset from the bone's particle at the draft, in the mesh's bind space, `(0, 0, 0)` past
    /// the count, `24 G`.
    pub stencil_rest: Vec<[f32; 3]>,
}

impl GarmentBones {
    /// How many bones.
    pub fn len(&self) -> usize {
        self.node.len()
    }

    /// Whether the cloth has no bone.
    pub fn is_empty(&self) -> bool {
        self.node.is_empty()
    }

    /// The rotation of bone `g` for the particles `x`, row-major: the proper rotation that best carries each stencil
    /// offset at the draft onto the offset it has now. The indices must be in range, as the reader checks.
    pub fn rotation(&self, g: usize, x: &[[f32; 3]]) -> [[f64; 3]; 3] {
        let p = wide(x[self.particle[g] as usize]);
        let rows = g * STENCIL_MAX..g * STENCIL_MAX + self.stencil_count[g] as usize;
        // Horn's S: S[a][b] = sum_k r_k[a] q_k[b], the rest offset r_k and the offset q_k it has now.
        let mut s = [[0.0_f64; 3]; 3];
        for (&particle, rest) in self.stencil[rows.clone()].iter().zip(&self.stencil_rest[rows]) {
            let now = wide(x[particle as usize]);
            let q = [now[0] - p[0], now[1] - p[1], now[2] - p[2]];
            let r = wide(*rest);
            for (a, row) in s.iter_mut().enumerate() {
                for (b, cell) in row.iter_mut().enumerate() {
                    *cell += r[a] * q[b];
                }
            }
        }
        rotation_of(&s)
    }

    /// The skinning matrix of bone `g`, `[R | p - R b]`, for the particles `x` and its bind position `bind` (the
    /// translation of the inverse of its inverse bind matrix).
    pub fn skinning(&self, g: usize, x: &[[f32; 3]], bind: [f64; 3]) -> BoneSkinning {
        let r = self.rotation(g, x);
        let p = wide(x[self.particle[g] as usize]);
        core::array::from_fn(|row| {
            let turned = r[row][0] * bind[0] + r[row][1] * bind[1] + r[row][2] * bind[2];
            [r[row][0] as f32, r[row][1] as f32, r[row][2] as f32, (p[row] - turned) as f32]
        })
    }
}

fn wide(v: [f32; 3]) -> [f64; 3] {
    v.map(f64::from)
}

/// The proper rotation `R` that maximises `sum_k q_k . (R r_k)` for Horn's `S = sum_k r_k q_k^T`, row-major: the unit
/// quaternion of the largest eigenvalue of Horn's `N` (DOI 10.1364/JOSAA.4.000629, eq. 4.6), as a matrix. A stencil
/// with no offset at all (`S` = 0) gives the identity.
fn rotation_of(s: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = *s;
    let n = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let [w, x, y, z] = largest_eigenvector(n);
    let length = (w * w + x * x + y * y + z * z).sqrt();
    let (w, x, y, z) = (w / length, x / length, y / length, z / length);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// The eigenvector of the largest eigenvalue of a symmetric 4 x 4 matrix, by the cyclic Jacobi method (Golub and Van
/// Loan, *Matrix Computations*, 4th ed., algorithm 8.5.3; the rotation of Press et al., *Numerical Recipes*, 3rd ed.,
/// 11.1). Of two equal largest eigenvalues it takes the first on the diagonal.
fn largest_eigenvector(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let norm: f64 = a.iter().flatten().map(|e| e * e).sum();
    for _ in 0..JACOBI_SWEEPS_MAX {
        let off: f64 =
            (0..4).flat_map(|p| (p + 1..4).map(move |q| (p, q))).map(|(p, q)| a[p][q] * a[p][q]).sum();
        if off <= f64::EPSILON * f64::EPSILON * norm {
            break;
        }
        for p in 0..3 {
            for q in p + 1..4 {
                if a[p][q] == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let (kp, kq) = (row[p], row[q]);
                    row[p] = c * kp - s * kq;
                    row[q] = s * kp + c * kq;
                }
                let (above, below) = a.split_at_mut(q);
                for (pk, qk) in above[p].iter_mut().zip(below[0].iter_mut()) {
                    let (pv, qv) = (*pk, *qk);
                    *pk = c * pv - s * qv;
                    *qk = s * pv + c * qv;
                }
                for row in v.iter_mut() {
                    let (kp, kq) = (row[p], row[q]);
                    row[p] = c * kp - s * kq;
                    row[q] = s * kp + c * kq;
                }
            }
        }
    }
    let mut best = 0;
    for i in 1..4 {
        if a[i][i] > a[best][best] {
            best = i;
        }
    }
    [v[0][best], v[1][best], v[2][best], v[3][best]]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rotation about the unit axis `u` by `angle` radians, row-major (Rodrigues).
    fn axis_angle(u: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
        let (s, c) = angle.sin_cos();
        let k = 1.0 - c;
        let [x, y, z] = u;
        [
            [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
        ]
    }

    fn apply(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
        core::array::from_fn(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2])
    }

    /// One bone on particle 0 with a stencil of the other particles of `rest`, its rest offsets those of `rest`.
    fn bone(rest: &[[f32; 3]]) -> GarmentBones {
        let count = rest.len() - 1;
        let mut stencil = vec![NO_PARTICLE; STENCIL_MAX];
        let mut stencil_rest = vec![[0.0; 3]; STENCIL_MAX];
        for k in 0..count {
            stencil[k] = k as u32 + 1;
            stencil_rest[k] = core::array::from_fn(|i| rest[k + 1][i] - rest[0][i]);
        }
        GarmentBones {
            node: vec![0],
            slot: vec![0],
            particle: vec![0],
            stencil_count: vec![count as u32],
            stencil,
            stencil_rest,
        }
    }

    /// A flat stencil (a cloth's: its particles lie in a plane), turned rigidly by rotations of every size and axis,
    /// and turned over: the fit gives each rotation back, and the skinning matrix carries the bind position onto the
    /// particle. A stencil turned over by a reflection would need `det = -1`; a flat one is fitted by a rotation.
    #[test]
    fn a_rigidly_turned_flat_stencil_gives_its_turn_back() {
        let rest: Vec<[f32; 3]> =
            vec![[0.1, 0.2, 0.3], [0.12, 0.2, 0.3], [0.1, 0.2, 0.32], [0.085, 0.2, 0.31], [0.11, 0.2, 0.285]];
        let bones = bone(&rest);
        for (axis, angle) in [
            ([0.0, 1.0, 0.0], 0.0),
            ([0.0, 1.0, 0.0], 0.7),
            ([1.0, 0.0, 0.0], 3.0),
            ([0.267_261_2, 0.534_522_5, 0.801_783_7], -2.2),
            ([0.0, 0.0, 1.0], core::f64::consts::PI),
        ] {
            let turn = axis_angle(axis, angle);
            let moved = [0.4, -0.1, 0.05];
            let x: Vec<[f32; 3]> = rest
                .iter()
                .map(|p| {
                    let t = apply(&turn, wide(*p));
                    core::array::from_fn(|i| (t[i] + moved[i]) as f32)
                })
                .collect();
            let fitted = bones.rotation(0, &x);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (fitted[i][j] - turn[i][j]).abs() < 1e-5,
                        "axis {axis:?} angle {angle}: {fitted:?} against {turn:?}"
                    );
                }
            }
            let m = bones.skinning(0, &x, wide(rest[0]));
            for i in 0..3 {
                let carried = f64::from(m[i][0]) * f64::from(rest[0][0])
                    + f64::from(m[i][1]) * f64::from(rest[0][1])
                    + f64::from(m[i][2]) * f64::from(rest[0][2])
                    + f64::from(m[i][3]);
                assert!(
                    (carried - f64::from(x[0][i])).abs() < 1e-6,
                    "the bind position lands on the particle"
                );
            }
        }
    }

    /// A stencil that is stretched and sheared as well as turned is fitted by a proper rotation (orthonormal, det 1).
    #[test]
    fn a_deformed_stencil_is_fitted_by_a_proper_rotation() {
        let rest: Vec<[f32; 3]> = vec![
            [0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.0, 0.0, 0.02],
            [-0.02, 0.001, 0.0],
            [0.0, -0.001, -0.02],
        ];
        let bones = bone(&rest);
        let x: Vec<[f32; 3]> =
            rest.iter().map(|p| [p[0] * 1.3 + p[2] * 0.4, p[1] - p[0], -p[2] * 0.8]).collect();
        let r = bones.rotation(0, &x);
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| r[i][k] * r[j][k]).sum();
                assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12, "{r:?} is not orthonormal");
            }
        }
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert!((det - 1.0).abs() < 1e-12, "det {det}");
    }
}
