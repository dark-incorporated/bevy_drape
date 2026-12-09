//! The XPBD step: eight substeps of one coloured, symmetric Gauss-Seidel pass at 480 Hz, in `f32` or `f64`.
//!
//! This is `golem_blender.dressing.xpbd.step` (Python, `f64`) written again, operation for operation; the
//! golden files in `tests/golden/` hold the two together, and `f64` matches them bit for bit. The method is
//! XPBD (Macklin, Müller and Chentanez, DOI 10.1145/2994258.2994272) with small steps (Macklin et al., DOI
//! 10.1145/3309486.3340247): one pass per substep, so a constraint's multiplier starts every substep at
//! 0 and is not stored. The pass is symmetric (see below). The per-edge stretch, the pins at inverse mass 0 and the velocity update are those of
//! Müller et al., *Position based dynamics* (DOI 10.1016/j.jvcir.2007.01.005); the tethers are the long range
//! attachments of Kim, Chentanez and Müller-Fischer (DOI 10.2312/SCA/SCA12/305-310); the bend is Bergou et
//! al.'s quadratic model (DOI 10.2312/SGP/SGP06/227-230) as a vector constraint with a rest residual.
//!
//! # The determinism contract
//!
//! Inside the step there is `+ - * /` and [`Real::sqrt`], nothing else: no `mul_add` (Rust does not fuse a
//! multiply and an add unless asked, and this crate never asks), no trigonometry, no `exp`, no `powf`. Every sum
//! is written out left to right, as the reference writes it. Constraints run in the order the rig stores them
//! (colour 0's rows, then colour 1's, and so on); no particle occurs twice in a colour, so a row's reads do not
//! depend on another row of its colour. Nothing is parallel.
//!
//! # One substep
//!
//! Substep `s` (0..8) reads the pose interpolated `t = (s + 1) / 8` of the way from the frame's first pose to
//! its last (`a + (b - a) * t`, exact in binary), and does, in order:
//!
//! 1. **predict**: a free particle `p = (x + dt v) + g dt^2`; a pin `p = target`;
//! 2. **distance** and 3. **bend**, one symmetric pass: the colours of the distance rows (stretch and shear), then of the
//!    bend stencils (Bergou's quadratic bend with the rest residual), forward, and then the same colours back, each once
//!    (the last bend colour is not run twice running);
//! 4. **tethers**: a particle farther than its length from its anchor goes to the sphere round the anchor;
//! 5. **max distance**: the same, round the skinned position;
//! 6. **backstop**: a particle behind the offset plane is pushed to it along the normal;
//!    6b. **ceiling**: a particle outside its ceiling's plane (a skinned layer worn over the cloth) goes back onto it;
//! 7. **capsules**, then **spheres**, in listed order: a free particle inside one is pushed out to its surface;
//! 8. **velocity**: `v = ((q - x) / dt) (1 - damping dt)`, and `x = p`, where `q` is `p` less, for each one-sided
//!    projection of 6 to 7 that moved the particle (a *contact*: the backstop, the ceiling, a capsule or a sphere; not a
//!    tether or a max distance), in the order they ran, the part of the particle's move over the substep relative to the
//!    surface it was pushed onto that the contact does not allow. Normal: all of it (restitution 0). Tangent, the slip
//!    `w`: Coulomb friction (Macklin et al., DOI 10.1145/2601097.2601152; Müller et al., DOI 10.1016/j.jvcir.2007.01.005)
//!    removes `w min(1, mu d / |w|)`, `d` being the normal correction the projection made and `mu`
//!    [`CONTACT_FRICTION`]. A projection otherwise returns as speed, and a particle wedged between two surfaces is thrown
//!    from one to the other (golem_mcp issue 401).
//!
//! The tethers come after the distance and bend constraints and before the colliders, which must win: a
//! particle inside the body is worse than one past its tether (the reference's revision log has the
//! measurement). The ceiling comes after the backstop: where the two planes cross (they do not once the stack has
//! shared the room between them, [`crate::kernel`]) the layer worn over the cloth wins.

use crate::pose::{Pose, PoseError};
use crate::real::Real;
use crate::rig::Rig;
use crate::{SUBSTEP_S, SUBSTEPS_PER_FRAME};
use core::fmt;

/// The Coulomb coefficient of cloth on a contact's surface: the most of a contact's tangential slip over a substep that
/// friction removes, as a multiple of the contact's normal correction (see the module docs). One value for static and
/// kinetic friction: the stick and the slide branches meet where the slip is this much of the depth, so friction is one
/// continuous function of the slip. Calibrated, not a material's (dry skin on textile measures 0.25 to 0.9: Derler and
/// Gerhardt 2011, DOI 10.1007/s11249-011-9854-y; Temel, Johnson and Lloyd 2022, DOI 10.1007/s11249-021-01560-5):
/// a position-level friction takes a particle's whole slip over a substep, and its depth is one substep's correction,
/// not a force. The most that keeps golem_mcp's 40 sit cells at rest as without it and still stops the leather cape's
/// chatter (golem_mcp issue 401).
pub const CONTACT_FRICTION: f64 = 0.10;

/// Positions and velocities of one cloth.
#[derive(Debug, Clone, PartialEq)]
pub struct State<T> {
    /// Positions, `N`.
    pub x: Vec<[T; 3]>,
    /// Velocities, `N`.
    pub v: Vec<[T; 3]>,
}

impl<T: Real> State<T> {
    /// The rig's rest positions and zero velocity.
    pub fn at_rest(rig: &Rig<T>) -> Self {
        let rest = rig.arrays().rest.clone();
        let v = vec![[T::ZERO; 3]; rest.len()];
        Self { x: rest, v }
    }
}

/// What a frame's colliders and limits did, for tests and tuning: how many particle corrections each made.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrameReport {
    /// Per capsule, the particle pushes it made in the frame's eight substeps.
    pub capsule_pushes: Vec<u32>,
    /// Per sphere, the pushes it made.
    pub sphere_pushes: Vec<u32>,
    /// Tether corrections.
    pub tether_pulls: u32,
    /// Max-distance corrections.
    pub max_distance_pulls: u32,
    /// Backstop pushes.
    pub backstop_pushes: u32,
    /// Ceiling pushes.
    pub ceiling_pushes: u32,
}

/// A frame the step cannot run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepError {
    /// The state has the wrong number of particles.
    State {
        /// The cloth.
        cloth: String,
        /// What was wrong.
        detail: String,
    },
    /// A pose does not fit.
    Pose {
        /// The cloth.
        cloth: String,
        /// Which pose.
        which: &'static str,
        /// What was wrong.
        error: PoseError,
    },
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State { cloth, detail } => write!(f, "cloth {cloth:?}: state does not fit: {detail}"),
            Self::Pose { cloth, which, error } => write!(f, "cloth {cloth:?}: the {which} pose: {error}"),
        }
    }
}

impl std::error::Error for StepError {}

/// A rig compiled for stepping: the constants the step derives from it, computed once, and the scratch it
/// works in. A frame allocates nothing.
#[derive(Debug, Clone)]
pub struct ClothSim<T: Real> {
    rig: Rig<T>,
    dt: T,
    gravity_dt2: [T; 3],
    damping: T,
    /// `(w_a + w_b) + alpha / dt^2`, per distance row.
    distance_den: Vec<T>,
    /// `w_j K_j`, per stencil.
    bend_wk: Vec<[T; 4]>,
    /// `alpha / dt^2 + sum_j w_j K_j K_j`, per stencil.
    bend_den: Vec<T>,
    /// The colours of one substep's constraint pass, in order (see [`pass`]).
    pass: Vec<Colour>,
    p: Vec<[T; 3]>,
    pose: Pose<T>,
    /// The pose of the substep before: where the surfaces a contact rests on were a substep ago.
    before: Pose<T>,
    /// The substep's contacts, in the order the projections ran.
    contacts: Vec<Contact<T>>,
    /// The positions the velocity is taken from: `p` less each contact's normal move.
    q: Vec<[T; 3]>,
    report: FrameReport,
}

/// One projection of a one-sided constraint that moved a particle: the unit normal it pushed along, how far it pushed
/// (the normal correction) and how far the surface it pushed onto moved over the substep.
#[derive(Debug, Clone, Copy)]
struct Contact<T: Real> {
    particle: usize,
    normal: [T; 3],
    depth: T,
    surface: [T; 3],
}

/// One colour of the constraint pass: the rows `start..end` of the distance rows, or of the bend stencils.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Colour {
    Distance(usize, usize),
    Bend(usize, usize),
}

/// The colours of one substep's constraint pass: the distance colours then the bend colours, forward, and then the same
/// colours back, the last one not run twice running. A palindrome: the pass is a symmetric Gauss-Seidel sweep.
///
/// Why symmetric. One forward Gauss-Seidel sweep is not self-adjoint in the mass metric: the correction it applies is not
/// the gradient of any potential, so it does work on the cloth, and a damped, stiff, closed or over-braced net gains energy
/// from it. Linearised about rest on a pinned 8 x 6 tube, a forward sweep's correction is 29 % non-conservative and the
/// frame map's spectral radius 1.009 at 8 substeps and 1.28 at 32 (it pumps, x74 in 400 frames, and more with more
/// substeps); the forward-and-back sweep's is 1e-9 and 0.86 and 0.80, under the 0.905 of the damping alone
/// (`Ladvien/golem_mcp` issues 370 and 388, `tests/rest.rs`). Forward then backward is symmetric Gauss-Seidel, SSOR with
/// relaxation 1 (Saad, *Iterative Methods for Sparse Linear Systems*, SIAM 2003, DOI 10.1137/1.9780898718003); XPBD's
/// system, eq. 16 of Macklin, Müller and Chentanez (DOI 10.1145/2994258.2994272), is symmetric positive definite, which a
/// symmetric sweep respects and a one-way sweep does not; Bridson, Fedkiw and Anderson (DOI 10.1145/566570.566623) note
/// the bias of a Gauss-Seidel order. Repeating a forward sweep does not help (four forward iterations a substep still pump 24 of 50 tube and
/// fabric cases), reversing it does not, and neither does alternating its direction.
fn pass(distance_colour_ends: &[u32], bend_colour_ends: &[u32]) -> Vec<Colour> {
    let mut forward = Vec::with_capacity(distance_colour_ends.len() + bend_colour_ends.len());
    let mut start = 0;
    for &end in distance_colour_ends {
        forward.push(Colour::Distance(start, end as usize));
        start = end as usize;
    }
    start = 0;
    for &end in bend_colour_ends {
        forward.push(Colour::Bend(start, end as usize));
        start = end as usize;
    }
    let back: Vec<Colour> = forward.iter().rev().skip(1).copied().collect();
    forward.extend(back);
    forward
}

#[inline(always)]
fn dot<T: Real>(a: [T; 3], b: [T; 3]) -> T {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline(always)]
fn length<T: Real>(a: [T; 3]) -> T {
    dot(a, a).sqrt()
}

#[inline(always)]
fn sub<T: Real>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

impl<T: Real> ClothSim<T> {
    /// Compiles `rig`.
    pub fn new(rig: Rig<T>) -> Self {
        let dt = T::from_f64(SUBSTEP_S);
        let dt2 = dt * dt;
        let a = rig.arrays();
        let w = &a.inverse_mass;
        let gravity_dt2 = a.gravity_mps2.map(|g| g * dt2);
        let damping = T::ONE - a.damping_per_s * dt;
        let distance_den = a
            .distance_pairs
            .iter()
            .zip(&a.distance_compliance)
            .map(|(pair, &alpha)| (w[pair[0] as usize] + w[pair[1] as usize]) + alpha / dt2)
            .collect();
        let mut bend_wk = Vec::with_capacity(a.bend_ids.len());
        let mut bend_den = Vec::with_capacity(a.bend_ids.len());
        for ((ids, k), &alpha) in a.bend_ids.iter().zip(&a.bend_k).zip(&a.bend_compliance) {
            let wk = [0, 1, 2, 3].map(|j| w[ids[j] as usize] * k[j]);
            let mut den = alpha / dt2;
            for j in 0..4 {
                den = den + wk[j] * k[j];
            }
            bend_wk.push(wk);
            bend_den.push(den);
        }
        let pose = Pose::zeros(&rig);
        let report = FrameReport {
            capsule_pushes: vec![0; a.capsule_radius_a_m.len()],
            sphere_pushes: vec![0; a.sphere_radius_m.len()],
            ..FrameReport::default()
        };
        let p = vec![[T::ZERO; 3]; a.rest.len()];
        let pass = pass(&a.distance_colour_ends, &a.bend_colour_ends);
        let (before, contacts, q) = (pose.clone(), Vec::new(), p.clone());
        Self {
            dt,
            gravity_dt2,
            damping,
            distance_den,
            bend_wk,
            bend_den,
            pass,
            p,
            pose,
            before,
            contacts,
            q,
            report,
            rig,
        }
    }

    /// The rig this simulation runs.
    pub fn rig(&self) -> &Rig<T> {
        &self.rig
    }

    /// What the last frame's colliders and limits did.
    pub fn report(&self) -> &FrameReport {
        &self.report
    }

    /// One frame, from the pose `first` to the pose `last`: eight substeps, in place.
    pub fn step_frame(
        &mut self,
        state: &mut State<T>,
        first: &Pose<T>,
        last: &Pose<T>,
    ) -> Result<&FrameReport, StepError> {
        self.step_substeps(state, first, last, SUBSTEPS_PER_FRAME)
    }

    /// `count` substeps of [`SUBSTEP_S`] each, in place, from the pose `first` to the pose `last`: substep `s`
    /// (0-based) reads the pose `(s + 1) / count` of the way. `count` of [`SUBSTEPS_PER_FRAME`] is
    /// [`ClothSim::step_frame`], the same operations in the same order. A runtime that steps a variable frame
    /// time as a whole number of substeps uses this: the step has no other clock.
    pub fn step_substeps(
        &mut self,
        state: &mut State<T>,
        first: &Pose<T>,
        last: &Pose<T>,
        count: usize,
    ) -> Result<&FrameReport, StepError> {
        let cloth = || self.rig.arrays().name.clone();
        let n = self.rig.particle_count();
        if state.x.len() != n || state.v.len() != n {
            return Err(StepError::State {
                cloth: cloth(),
                detail: format!(
                    "x has {} rows and v has {}, the cloth has {n} particles",
                    state.x.len(),
                    state.v.len()
                ),
            });
        }
        for (which, pose) in [("first", first), ("last", last)] {
            pose.fits(&self.rig).map_err(|error| StepError::Pose { cloth: cloth(), which, error })?;
        }
        self.report.capsule_pushes.fill(0);
        self.report.sphere_pushes.fill(0);
        self.report.tether_pulls = 0;
        self.report.max_distance_pulls = 0;
        self.report.backstop_pushes = 0;
        self.report.ceiling_pushes = 0;
        // The pose before the first substep is the first pose itself: the same arithmetic as every other, at t = 0.
        Pose::lerp_into(first, last, T::ZERO, &mut self.before);
        for s in 0..count {
            let t = T::from_f64((s + 1) as f64 / count as f64);
            Pose::lerp_into(first, last, t, &mut self.pose);
            self.substep(state);
            core::mem::swap(&mut self.pose, &mut self.before);
        }
        Ok(&self.report)
    }

    fn substep(&mut self, state: &mut State<T>) {
        let Self {
            rig,
            dt,
            gravity_dt2,
            damping,
            distance_den,
            bend_wk,
            bend_den,
            pass,
            p,
            pose,
            before,
            contacts,
            q,
            report,
        } = self;
        contacts.clear();
        let a = rig.arrays();
        let w = &a.inverse_mass;
        let (x, v) = (&mut state.x, &mut state.v);

        // 1. Predict. A pin is set here once: its inverse mass is 0, so nothing below moves it.
        for i in 0..p.len() {
            if w[i] > T::ZERO {
                for k in 0..3 {
                    p[i][k] = (x[i][k] + *dt * v[i][k]) + gravity_dt2[k];
                }
            } else {
                p[i] = pose.target[i];
            }
        }

        // 2. and 3. Distance and bend: one symmetric pass, colour by colour.
        for colour in pass.iter() {
            match *colour {
                Colour::Distance(start, end) => {
                    for (row, &den) in distance_den.iter().enumerate().take(end).skip(start) {
                        let pair = a.distance_pairs[row];
                        let (ia, ib) = (pair[0] as usize, pair[1] as usize);
                        let (pa, pb) = (p[ia], p[ib]);
                        let d = sub(pa, pb);
                        let l = length(d);
                        if l > T::ZERO {
                            let delta = (a.distance_rest_m[row] - l) / den;
                            let ca = w[ia] * delta;
                            let cb = w[ib] * delta;
                            for k in 0..3 {
                                let n = d[k] / l;
                                p[ia][k] = pa[k] + ca * n;
                                p[ib][k] = pb[k] - cb * n;
                            }
                        }
                    }
                }
                Colour::Bend(start, end) => {
                    for (row, &den) in bend_den.iter().enumerate().take(end).skip(start) {
                        let q = a.bend_ids[row].map(|i| i as usize);
                        let (k, wk, rest) = (a.bend_k[row], bend_wk[row], a.bend_rest_m[row]);
                        for axis in 0..3 {
                            let c = (((k[0] * p[q[0]][axis] + k[1] * p[q[1]][axis]) + k[2] * p[q[2]][axis])
                                + k[3] * p[q[3]][axis])
                                - rest[axis];
                            let delta = (-c) / den;
                            for j in 0..4 {
                                p[q[j]][axis] = p[q[j]][axis] + wk[j] * delta;
                            }
                        }
                    }
                }
            }
        }

        // 4. Tethers. Every anchor is a pin, which no row moves, so the order does not matter.
        for ((&i, &anchor), &limit) in a.tether_particle.iter().zip(&a.tether_anchor).zip(&a.tether_length_m)
        {
            let (i, anchor) = (i as usize, anchor as usize);
            let c = p[anchor];
            let d = sub(p[i], c);
            let l = length(d);
            if l > limit {
                report.tether_pulls += 1;
                for k in 0..3 {
                    p[i][k] = c[k] + (d[k] / l) * limit;
                }
            }
        }

        // 5. Max distance, round the skinned position.
        for (&i, &limit) in a.max_distance_particle.iter().zip(&a.max_distance_m) {
            let i = i as usize;
            let c = pose.target[i];
            let d = sub(p[i], c);
            let l = length(d);
            if l > limit {
                report.max_distance_pulls += 1;
                for k in 0..3 {
                    p[i][k] = c[k] + (d[k] / l) * limit;
                }
            }
        }

        // 6. Backstop. The interpolated normal is not exactly unit length, so the push divides by n . n. A
        // row that does not push still writes `q + n * 0`, as the reference does.
        for (row, (&i, &offset)) in a.backstop_particle.iter().zip(&a.backstop_offset_m).enumerate() {
            let i = i as usize;
            let (s, n) = (pose.backstop_position[row], pose.backstop_normal[row]);
            let q = p[i];
            let depth = dot(n, sub(q, s));
            let penetration = depth + offset;
            let inside = penetration < T::ZERO;
            let push = if inside { (-penetration) / dot(n, n) } else { T::ZERO };
            if inside {
                report.backstop_pushes += 1;
                let len = dot(n, n).sqrt();
                let normal = [n[0] / len, n[1] / len, n[2] / len];
                let moved = (-penetration) / len;
                contacts.push(Contact {
                    particle: i,
                    normal,
                    depth: moved,
                    surface: sub(s, before.backstop_position[row]),
                });
            }
            for k in 0..3 {
                p[i][k] = q[k] + n[k] * push;
            }
        }

        // 6b. Ceiling: the backstop with no offset, on the other side. The normal points into the layer's inside, so a
        // particle outside the layer (`depth < 0`) goes back onto the plane.
        for (row, &i) in a.ceiling_particle.iter().enumerate() {
            let i = i as usize;
            let (s, n) = (pose.ceiling_position[row], pose.ceiling_normal[row]);
            let q = p[i];
            let depth = dot(n, sub(q, s));
            let outside = depth < T::ZERO;
            let push = if outside { (-depth) / dot(n, n) } else { T::ZERO };
            if outside {
                report.ceiling_pushes += 1;
                let len = dot(n, n).sqrt();
                let normal = [n[0] / len, n[1] / len, n[2] / len];
                let moved = (-depth) / len;
                contacts.push(Contact {
                    particle: i,
                    normal,
                    depth: moved,
                    surface: sub(s, before.ceiling_position[row]),
                });
            }
            for k in 0..3 {
                p[i][k] = q[k] + n[k] * push;
            }
        }

        // 7. Capsules in listed order, then spheres. A capsule is tapered: the hull of a sphere of radius `ra` at
        // `a` and one of `rb` at `b` (a sphere-mesh edge, Thiery, Guy and Boubekeur, 10.1145/2508363.2508384); equal
        // radii make `slope` exactly 0 and this a round capsule. A particle outside the capsule's box is not pushed
        // by the exact test either, so it is skipped (`capsule_box`).
        for c in 0..a.capsule_radius_a_m.len() {
            let (ra, rb) = (a.capsule_radius_a_m[c], a.capsule_radius_b_m[c]);
            let (ca, cb) = (pose.capsule_a[c], pose.capsule_b[c]);
            let ab = sub(cb, ca);
            let ab2 = dot(ab, ab);
            let dr = ra - rb;
            let slope = dr / (ab2 * (ab2 - dr * dr)).sqrt();
            let (low, high) = capsule_box(ca, cb, if rb > ra { rb } else { ra });
            // How far the axis's ends moved over the substep: the surface moves as the axis point it rests on.
            let da = sub(ca, before.capsule_a[c]);
            let db = sub(cb, before.capsule_b[c]);
            let mut pushes = 0;
            for i in 0..p.len() {
                let at = p[i];
                let outside = (at[0] < low[0] || at[0] > high[0])
                    || (at[1] < low[1] || at[1] > high[1])
                    || (at[2] < low[2] || at[2] > high[2]);
                if w[i] > T::ZERO && !outside {
                    let ap = sub(at, ca);
                    let apab = dot(ap, ab);
                    let along = apab / ab2;
                    let off2 = dot(ap, ap) - along * apab;
                    // max(off2, 0), with a NaN left as it is.
                    let off = (if off2 < T::ZERO { T::ZERO } else { off2 }).sqrt();
                    let along = along - off * slope;
                    // min(max(along, 0), 1), with a NaN (a capsule of no length) left as it is.
                    let along = if along < T::ZERO { T::ZERO } else { along };
                    let along = if along > T::ONE { T::ONE } else { along };
                    let q = [ca[0] + ab[0] * along, ca[1] + ab[1] * along, ca[2] + ab[2] * along];
                    if let Some((normal, depth)) = push_out(&mut p[i], q, ra + along * (rb - ra)) {
                        pushes += 1;
                        let surface = [
                            da[0] + (db[0] - da[0]) * along,
                            da[1] + (db[1] - da[1]) * along,
                            da[2] + (db[2] - da[2]) * along,
                        ];
                        contacts.push(Contact { particle: i, normal, depth, surface });
                    }
                }
            }
            report.capsule_pushes[c] += pushes;
        }
        for (c, &radius) in a.sphere_radius_m.iter().enumerate() {
            let centre = pose.sphere_centre[c];
            let surface = sub(centre, before.sphere_centre[c]);
            let mut pushes = 0;
            for i in 0..p.len() {
                if w[i] > T::ZERO {
                    if let Some((normal, depth)) = push_out(&mut p[i], centre, radius) {
                        pushes += 1;
                        contacts.push(Contact { particle: i, normal, depth, surface });
                    }
                }
            }
            report.sphere_pushes[c] += pushes;
        }

        // 8. Velocity: the position's move less, for each contact in the order it ran, the part of the particle's move
        // relative to its surface that the contact does not allow: all of its normal part (restitution 0) and its
        // tangential part by Coulomb friction (see the module docs).
        let mu = T::from_f64(CONTACT_FRICTION);
        q.copy_from_slice(p);
        for c in contacts.iter() {
            let i = c.particle;
            let r = sub(sub(q[i], x[i]), c.surface);
            let normal_move = dot(r, c.normal);
            let slip = [
                r[0] - c.normal[0] * normal_move,
                r[1] - c.normal[1] * normal_move,
                r[2] - c.normal[2] * normal_move,
            ];
            let slip_length = length(slip);
            let removed = if slip_length <= mu * c.depth { T::ONE } else { (mu * c.depth) / slip_length };
            for k in 0..3 {
                q[i][k] = (q[i][k] - c.normal[k] * normal_move) - slip[k] * removed;
            }
        }
        for i in 0..p.len() {
            for k in 0..3 {
                v[i][k] = ((q[i][k] - x[i][k]) / *dt) * *damping;
                x[i][k] = p[i][k];
            }
        }
    }
}

/// A free particle inside `radius` of `nearest` goes to the sphere's surface, along the line from it; one exactly
/// on `nearest` has no direction and stays. Returns the unit normal it was pushed along, and how far, if it moved.
#[inline(always)]
fn push_out<T: Real>(p: &mut [T; 3], nearest: [T; 3], radius: T) -> Option<([T; 3], T)> {
    let d = sub(*p, nearest);
    let l = length(d);
    if l < radius && l > T::ZERO {
        let n = [d[0] / l, d[1] / l, d[2] / l];
        for k in 0..3 {
            p[k] = nearest[k] + n[k] * radius;
        }
        Some((n, radius - l))
    } else {
        None
    }
}

/// How much wider than its radius a capsule's box is, as a fraction of the box's size (the largest coordinate of the
/// capsule's ends, plus the radius). The rounding of the capsule test moves its nearest point and its distance by a
/// few units in the last place of those coordinates: at most about 5e-7 of them in `f32` (2^-24 a rounding, a handful
/// of roundings) and far less in `f64`. This is 200 times that, so the box never cuts off a particle the test pushes.
const CAPSULE_BOX_SLACK: f64 = 1.0e-4;

/// The box round the capsule from `a` to `b` of `radius` (a tapered capsule's larger), as its lowest and highest
/// corners: a particle outside it is farther from the segment than `radius` on one axis alone, so the capsule test
/// does not push it. A capsule with a NaN gives a box that skips nothing the test would push: the test pushes nothing
/// with a NaN.
#[inline(always)]
fn capsule_box<T: Real>(a: [T; 3], b: [T; 3], radius: T) -> ([T; 3], [T; 3]) {
    let mut size = T::ZERO;
    for v in a.into_iter().chain(b) {
        if v > size {
            size = v;
        }
        if -v > size {
            size = -v;
        }
    }
    let reach = radius + T::from_f64(CAPSULE_BOX_SLACK) * (size + radius);
    let low = core::array::from_fn(|k| (if b[k] < a[k] { b[k] } else { a[k] }) - reach);
    let high = core::array::from_fn(|k| (if b[k] > a[k] { b[k] } else { a[k] }) + reach);
    (low, high)
}
