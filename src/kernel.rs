//! The stack's step, generic over [`Real`] and free of the engine: the cloths of one character, stepped together,
//! inner first, over poses the caller has made.
//!
//! A cape over a simulated skirt cannot take the skirt's surface from the skin: the skirt moves. So the cloths
//! of a file (in the order the file lists them, inner first) are one stack. A backstop row that names an inner
//! cloth (a [`SimRead`]) reads a triangle of that cloth's proxy at the start of the stepped window (before the
//! inner cloth stepped) and at its end (after). A backstop row on the skin ([`SkinRows`]) reads the nearest
//! triangles of the skin surface to its particle, picked at each window ([`crate::surface`]). The kernel puts the rows'
//! surface points and normals into the window's two poses. The step is unchanged: it still sees only a pose. This is
//! `golem_blender.dressing.xpbd.stack.ClothStack`, without the batch axis, in `f32` (the game: `ClothStack`
//! poses it from a skeleton and the file's own arrays) or in `f64` (the evaluator's solve, which poses it from its
//! own transforms).
//!
//! The kernel does not pose anything. The caller writes, for each window, the body's pose at the window's start
//! into every [`Layer::prev`] and at its end into every [`Layer::next`] (the backstop rows that read a cloth or the
//! skin are left to the kernel), and the skin surface's vertices at both ends (`prev_surface_mut`,
//! `next_surface_mut`), refits the surface ([`Kernel::refit_prev`], [`Kernel::refit_next`]) and calls
//! [`Kernel::step`]. A caller whose windows follow one another calls [`Kernel::advance`] after a step, which makes
//! the window's end the next one's start; one whose windows do not (the evaluator's hold after a ramp) writes
//! `prev` again.
//!
//! # The ceiling (spec 4.3, `Ladvien/golem_mcp` issue 327)
//!
//! A skinned layer worn over a cloth (a belt over a dress, boots over trousers) is a surface the cloth must stay inside
//! of: the cloth's ceiling ([`CeilingInput`]), its own surface, wound inward so that a plane's normal points from the
//! layer to the cloth under it. The caller poses it at both ends of every window as it poses the skin surface
//! ([`Layer::prev_ceiling_mut`], [`Layer::next_ceiling_mut`], refitted by [`Kernel::refit_prev`] and
//! [`Kernel::refit_next`]). A ceiling row's plane is made as a skin row's ([`crate::surface`]) on that surface, at the
//! row's standoff: wound inward, the inside of a cuff is a groove, which the groove offset reads as it reads an armpit
//! (the outside with a negated standoff would read it as a ridge).
//!
//! Where the backstop and the ceiling leave a particle less room than their two standoffs, the room is shared (the
//! pinch rule, [`pinch_share`]): with both planes made at standoff 0, `axis = n_b - n_c`, `room = axis . (q_c - q_b) /
//! |axis|`; where the surfaces face each other (`n_b . n_c < 0`) and `room < s_b + s_c`, both standoffs are multiplied by
//! `k = clamp(room / (s_b + s_c), 0, 1)`, so the two planes meet and the particle rests between the surfaces at the same
//! fraction of the gap. `k` is made for the window's start and for its end each.

use crate::pose::{Pose, triangle_plane};
use crate::real::Real;
use crate::rig::{Rig, RigArrays, RigError, RigRule};
use crate::step::{ClothSim, State, StepError};
use crate::surface::{self, Bvh, Candidate, Normals, Posed, SurfaceError, Topology, Wall};
use core::fmt;

/// Why a stack cannot be built or stepped.
#[derive(Debug, Clone, PartialEq)]
pub enum KernelError {
    /// A cloth's arrays are not a rig the step accepts.
    Rig(RigError),
    /// The step refused a frame.
    Step(StepError),
    /// A backstop row reads a triangle of an inner cloth that has collapsed to zero area.
    Surface {
        /// The reading cloth.
        cloth: String,
        /// The cloth it reads.
        below: String,
    },
    /// A cloth's skin rows read a skin surface the stack was not given, or one with no triangles.
    NoSurface {
        /// The cloth.
        cloth: String,
    },
    /// The skin surface gives a backstop row no plane in a pose.
    Pick {
        /// The reading cloth, or `surface` where the pose of the surface itself is the fault.
        cloth: String,
        /// What was wrong.
        error: SurfaceError,
    },
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rig(e) => e.fmt(f),
            Self::Step(e) => e.fmt(f),
            Self::Surface { cloth, below } => {
                write!(
                    f,
                    "cloth {cloth:?}: a backstop row reads a triangle of {below:?} that has collapsed to zero area"
                )
            }
            Self::NoSurface { cloth } => {
                write!(f, "cloth {cloth:?}: its backstop rows read a skin surface, and the stack has none")
            }
            Self::Pick { cloth, error } => write!(f, "cloth {cloth:?}: {error}"),
        }
    }
}

impl std::error::Error for KernelError {}

impl From<RigError> for KernelError {
    fn from(e: RigError) -> Self {
        Self::Rig(e)
    }
}
impl From<StepError> for KernelError {
    fn from(e: StepError) -> Self {
        Self::Step(e)
    }
}

/// The rows of one cloth's backstop that read the skin surface.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinRows<T> {
    /// How many of the surface's first triangles the cloth reads (the layers beneath it).
    pub surface_triangles: u32,
    /// The row of the backstop (`0..K`) each skin row is, `A`.
    pub rows: Vec<u32>,
    /// How far the plane stands out along its normal, `A`.
    pub standoff: Vec<T>,
}

/// One backstop row that reads a triangle of an inner cloth.
#[derive(Debug, Clone, PartialEq)]
pub struct SimRead<T> {
    /// The row of the backstop (`0..K`) this is.
    pub row: u32,
    /// The cloth below, earlier in the stack.
    pub cloth: u32,
    /// The triangle of that cloth's `triangles` it reads.
    pub triangle: u32,
    /// The barycentric coordinates of the point in the triangle.
    pub weights: [T; 3],
    /// How far the surface point is moved out along the normal.
    pub standoff: T,
}

/// The surface a cloth's ceiling rows read: the triangles of the skinned layers worn over it within reach, wound
/// inward (each layer's faces reversed), and their vertices at rest. The rows and their standoffs are the rig's
/// (`ceiling_particle`, `ceiling_standoff_m`).
#[derive(Debug, Clone, PartialEq)]
pub struct CeilingInput<T> {
    /// The triangles over the vertices, wound inward.
    pub triangles: Vec<[u32; 3]>,
    /// The vertices at rest, whose order the hierarchy is built in.
    pub rest: Vec<[f32; 3]>,
    /// As [`SurfaceInput::pick_band`].
    pub pick_band: T,
    /// As [`SurfaceInput::normal_area_min`].
    pub normal_area_min: T,
}

/// A cloth for the stack: its rig, its proxy's triangles, the rows of its backstop, and a cloth `C` the kernel
/// carries and never reads.
#[derive(Debug, Clone)]
pub struct ClothInput<T, C> {
    /// The cloth's name, in the kernel's errors.
    pub name: String,
    /// Whatever the caller keeps with the cloth: the game's file arrays, an evaluator's index.
    pub cloth: C,
    /// The step's arrays, validated by [`Rig::new`] when the kernel is built.
    pub rig: RigArrays<T>,
    /// The proxy's triangles over particles, which the cloths above read.
    pub triangles: Vec<[u32; 3]>,
    /// The backstop rows that lie on the skin, if the cloth has any.
    pub skin_rows: Option<SkinRows<T>>,
    /// The backstop rows that read a cloth below.
    pub sim_rows: Vec<SimRead<T>>,
    /// The surface the ceiling rows read, if the rig has any.
    pub ceiling: Option<CeilingInput<T>>,
}

/// The skin surface the skin rows read: topology, and rest vertices for the hierarchy that finds the nearest
/// triangle.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceInput<T> {
    /// The triangles over the vertices, wound outward.
    pub triangles: Vec<[u32; 3]>,
    /// The vertices at rest, whose order the hierarchy is built in.
    pub rest: Vec<[f32; 3]>,
    /// The width of the band of distances, nearest triangle to farthest, over which a candidate's weight falls from 1
    /// to 0.
    pub pick_band: T,
    /// The shortest sum of area-weighted normals that is a vertex normal.
    pub normal_area_min: T,
}

/// The backstop rows of one cloth that read one inner cloth.
#[derive(Debug, Clone)]
struct Read<T> {
    below: usize,
    rows: Vec<u32>,
    corners: Vec<[u32; 3]>,
    weights: Vec<[T; 3]>,
    standoff: Vec<T>,
}

/// Where the backstop row of a ceiling row's particle gets its plane: the `k`-th skin row, or row `k` of the `r`-th read
/// of an inner cloth.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Under {
    Skin(usize),
    Sim(usize, usize),
}

/// A cloth's ceiling: its surface posed at the two ends of a window, and each row's backstop row and band.
#[derive(Debug, Clone)]
struct Ceiling<T: Real> {
    surface: Skin<T>,
    /// The backstop row (`0..K`) of each ceiling row's particle, `L`.
    row: Vec<u32>,
    /// Where that row's plane comes from, `L`.
    under: Vec<Under>,
    /// That row's standoff, `L`.
    under_standoff: Vec<T>,
    /// The triangle each row picked last window, tried first in the next.
    hints: Vec<Option<u32>>,
    /// Each row's share of its standoffs in the window's pose being made (the pinch rule), `L`.
    share: Vec<T>,
    /// The candidates of every row, row after row; row `j`'s end at `band_end[j]`.
    band: Vec<Candidate<T>>,
    band_end: Vec<usize>,
}

/// What the pinch rule did in a layer's last window, counted at the window's end: ceiling rows whose standoffs it
/// shrank, and of those, rows it left no room at all.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CeilingReport {
    /// Rows whose two standoffs were shrunk to their share of the room.
    pub pinched: u32,
    /// Rows whose surfaces met or crossed: both standoffs at 0.
    pub no_room: u32,
}

/// One cloth of the stack: its compiled step, its state and its poses.
#[derive(Debug, Clone)]
pub struct Layer<T: Real, C> {
    /// What the caller keeps with the cloth ([`ClothInput::cloth`]).
    pub cloth: C,
    /// The cloth's name.
    pub name: String,
    sim: ClothSim<T>,
    skin_rows: Option<SkinRows<T>>,
    /// The proxy's triangles, which the cloths above read.
    triangles: Vec<[u32; 3]>,
    /// The triangle each skin row picked last window, tried first in the next (the answer does not depend on it).
    hints: Vec<Option<u32>>,
    /// The set of the skin surface's vertex normals the skin rows read: the one over as many triangles as they.
    normal_set: usize,
    /// Positions and velocities of the particles.
    pub state: State<T>,
    /// The body's pose at the start of the next window (at the end of the last one, after [`Kernel::advance`]).
    pub prev: Pose<T>,
    /// The body's pose at the end of the next window.
    pub next: Pose<T>,
    start: Pose<T>,
    end: Pose<T>,
    reads: Vec<Read<T>>,
    /// The candidates of every skin row in the window, row after row; row `k`'s end at `skin_band_end[k]`.
    skin_band: Vec<Candidate<T>>,
    skin_band_end: Vec<usize>,
    /// Each backstop row's share of its standoff in the pose being made, `K`: 1 but where the pinch rule shrank it.
    scale: Vec<T>,
    ceiling: Option<Ceiling<T>>,
    ceiling_report: CeilingReport,
}

impl<T: Real, C> Layer<T, C> {
    /// The rig the layer steps.
    pub fn rig(&self) -> &Rig<T> {
        self.sim.rig()
    }

    /// The two poses the step saw in the last window, backstop planes in: at the window's start and at its end. Before
    /// the first step, both are at the origin.
    pub fn window(&self) -> (&Pose<T>, &Pose<T>) {
        (&self.start, &self.end)
    }

    /// The body's pose at the end of the last window the layer stepped, once the caller has advanced: the pins'
    /// targets, the backstop surface and the colliders as the cloth saw them. (Its backstop rows are not set: the
    /// kernel puts the planes it picked or read into copies of the pose, which [`Layer::window`] gives.)
    pub fn pose(&self) -> &Pose<T> {
        &self.prev
    }

    /// The rows of the backstop that read the skin surface, if the cloth has any.
    pub fn skin_rows(&self) -> Option<&SkinRows<T>> {
        self.skin_rows.as_ref()
    }

    /// What the pinch rule did in the last window.
    pub fn ceiling_report(&self) -> CeilingReport {
        self.ceiling_report
    }

    /// The ceiling surface's vertices at the start of the next window, to be written, with the cloth that poses them
    /// (`None` if the cloth has no ceiling). [`Kernel::refit_prev`] must follow.
    pub fn prev_ceiling_mut(&mut self) -> Option<(&C, &mut [[T; 3]])> {
        self.ceiling.as_mut().map(|c| (&self.cloth, c.surface.prev_mut()))
    }

    /// The ceiling surface's vertices at the end of the next window, to be written, with the cloth that poses them
    /// (`None` if the cloth has no ceiling). [`Kernel::refit_next`] must follow.
    pub fn next_ceiling_mut(&mut self) -> Option<(&C, &mut [[T; 3]])> {
        self.ceiling.as_mut().map(|c| (&self.cloth, c.surface.next_mut()))
    }

    /// The ceiling surface's vertices at the start of the next window.
    pub fn prev_ceiling(&self) -> Option<&[[T; 3]]> {
        self.ceiling.as_ref().map(|c| c.surface.prev.vertices.as_slice())
    }

    /// The ceiling surface's vertices at the end of the next window.
    pub fn next_ceiling(&self) -> Option<&[[T; 3]]> {
        self.ceiling.as_ref().map(|c| c.surface.next.vertices.as_slice())
    }
}

/// A surface rows pick on (the skin surface, or a cloth's ceiling), posed at the two ends of a window.
#[derive(Debug, Clone)]
struct Skin<T: Real> {
    pick_band: T,
    normal_area_min: T,
    topology: Topology,
    bvh: Bvh,
    prev: Posed<T>,
    next: Posed<T>,
    /// The vertex normals of `prev` and of `next`, one set for each count of triangles a cloth reads.
    prev_normals: Vec<Normals<T>>,
    next_normals: Vec<Normals<T>>,
}

impl<T: Real> Skin<T> {
    /// The surface of `input`, with one set of vertex normals for each count of triangles in `limits` (ascending).
    fn new(
        triangles: Vec<[u32; 3]>,
        rest: &[[f32; 3]],
        pick_band: T,
        normal_area_min: T,
        limits: &[u32],
    ) -> Self {
        let topology = Topology::new(triangles, rest.len());
        let bvh = Bvh::build(&topology, rest);
        let posed = Posed::new(rest.len(), &bvh);
        let normals: Vec<Normals<T>> = limits.iter().map(|&limit| Normals::new(rest.len(), limit)).collect();
        Self {
            pick_band,
            normal_area_min,
            topology,
            bvh,
            prev: posed.clone(),
            next: posed,
            prev_normals: normals.clone(),
            next_normals: normals,
        }
    }

    fn prev_mut(&mut self) -> &mut [[T; 3]] {
        self.prev_normals.iter_mut().for_each(Normals::clear);
        self.prev.vertices.as_mut_slice()
    }

    fn next_mut(&mut self) -> &mut [[T; 3]] {
        self.next_normals.iter_mut().for_each(Normals::clear);
        self.next.vertices.as_mut_slice()
    }

    fn advance(&mut self) {
        core::mem::swap(&mut self.prev, &mut self.next);
        core::mem::swap(&mut self.prev_normals, &mut self.next_normals);
    }

    /// The band of the row at `p` on the surface at the window's end, among its first `limit` triangles, into `out`
    /// (cleared first); `hint` is updated. `None` when no triangle is below `limit`.
    fn band(&self, p: [T; 3], limit: u32, hint: &mut Option<u32>, out: &mut Vec<Candidate<T>>) -> Option<()> {
        let face =
            surface::band(&self.topology, &self.bvh, &self.next, p, self.pick_band, limit, *hint, out)?;
        *hint = Some(face);
        Some(())
    }

    /// The plane of the row at `p` with `candidates`, on the surface at the window's end (`end`) or its start, its
    /// vertex normals from set `set`.
    #[allow(clippy::too_many_arguments)]
    fn plane(
        &mut self,
        end: bool,
        set: usize,
        candidates: &[Candidate<T>],
        standoff: T,
        p: [T; 3],
        walls: &mut Vec<Wall<T>>,
    ) -> Result<([T; 3], [T; 3]), SurfaceError> {
        let (posed, normals) = if end {
            (&self.next, &mut self.next_normals[set])
        } else {
            (&self.prev, &mut self.prev_normals[set])
        };
        surface::blend_plane_kept(
            &self.topology,
            &posed.vertices,
            normals,
            candidates,
            standoff,
            p,
            walls,
            self.normal_area_min,
        )
    }
}

/// The pinch rule: the share `k` of both standoffs a particle's backstop and ceiling planes keep, from the two planes
/// at standoff 0 (point `qb`, normal `nb` of the backstop; `qc`, `nc` of the ceiling, its normal pointing into the
/// layer's inside) and the two standoffs `sb`, `sc`. Surfaces that do not face each other (`nb . nc >= 0`) do not
/// pinch: 1. Where they leave less room along `(nb - nc) / |nb - nc|` than both standoffs, `room / (sb + sc)` clamped to
/// `[0, 1]`. This is `golem_blender.dressing.xpbd.stack.pinch_share`, in the same order.
pub fn pinch_share<T: Real>(qb: [T; 3], nb: [T; 3], sb: T, qc: [T; 3], nc: [T; 3], sc: T) -> T {
    let dot = |a: [T; 3], b: [T; 3]| (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
    let axis = [nb[0] - nc[0], nb[1] - nc[1], nb[2] - nc[2]];
    let facing = dot(nb, nc) < T::ZERO;
    if !facing {
        return T::ONE;
    }
    let length = dot(axis, axis).sqrt();
    let room = dot(axis, [qc[0] - qb[0], qc[1] - qb[1], qc[2] - qb[2]]) / length;
    let need = sb + sc;
    if !(room < need && need > T::ZERO) {
        return T::ONE;
    }
    // numpy's maximum and minimum, as the reference has them: `max(x, 0)` is `x` where `x >= 0`.
    let share = room / need;
    let share = if share >= T::ZERO { share } else { T::ZERO };
    if share <= T::ONE { share } else { T::ONE }
}

/// The cloths of a character in stepping order.
#[derive(Debug, Clone)]
pub struct Kernel<T: Real, C> {
    layers: Vec<Layer<T, C>>,
    before: Vec<Vec<[T; 3]>>,
    skin: Option<Skin<T>>,
    /// The first cloth that reads the skin surface: its matrices pose the surface (every reading cloth is on the
    /// surface's skin).
    reader: Option<usize>,
    /// A row's candidates while its plane is made.
    candidates: Vec<surface::Candidate<T>>,
    /// The candidates' walls while a plane is made.
    walls: Vec<surface::Wall<T>>,
}

impl<T: Real, C> Kernel<T, C> {
    /// Compiles the cloths, in order, and the skin surface their skin rows read. Every cloth starts at its rest
    /// positions, with its poses at the origin.
    pub fn new(cloths: Vec<ClothInput<T, C>>, surface: Option<SurfaceInput<T>>) -> Result<Self, KernelError> {
        let reader = cloths.iter().position(|c| c.skin_rows.is_some());
        let mut limits: Vec<u32> =
            cloths.iter().filter_map(|c| c.skin_rows.as_ref().map(|b| b.surface_triangles)).collect();
        limits.sort_unstable();
        limits.dedup();
        let skin = match (reader, surface) {
            (Some(_), Some(file)) if !file.triangles.is_empty() => {
                Some(Skin::new(file.triangles, &file.rest, file.pick_band, file.normal_area_min, &limits))
            }
            (Some(reader), _) => return Err(KernelError::NoSurface { cloth: cloths[reader].name.clone() }),
            (None, _) => None,
        };
        let mut layers: Vec<Layer<T, C>> = Vec::with_capacity(cloths.len());
        for cloth in cloths {
            let rig = Rig::new(cloth.rig)?;
            let ceiling = ceiling_of(
                &cloth.name,
                rig.arrays(),
                cloth.skin_rows.as_ref(),
                &cloth.sim_rows,
                cloth.ceiling,
            )?;
            let state = State::at_rest(&rig);
            let rig_rows = rig.arrays().backstop_particle.len();
            let pose = Pose::zeros(&rig);
            let mut reads: Vec<Read<T>> = Vec::new();
            let mut inner: Vec<u32> = cloth.sim_rows.iter().map(|r| r.cloth).collect();
            inner.sort_unstable();
            inner.dedup();
            for below in inner {
                let rows: Vec<&SimRead<T>> = cloth.sim_rows.iter().filter(|r| r.cloth == below).collect();
                let triangles = &layers[below as usize].triangles;
                reads.push(Read {
                    below: below as usize,
                    rows: rows.iter().map(|r| r.row).collect(),
                    corners: rows.iter().map(|r| triangles[r.triangle as usize]).collect(),
                    weights: rows.iter().map(|r| r.weights).collect(),
                    standoff: rows.iter().map(|r| r.standoff).collect(),
                });
            }
            layers.push(Layer {
                cloth: cloth.cloth,
                name: cloth.name,
                hints: vec![None; cloth.skin_rows.as_ref().map_or(0, |b| b.rows.len())],
                normal_set: cloth
                    .skin_rows
                    .as_ref()
                    .map_or(0, |b| limits.partition_point(|&l| l < b.surface_triangles)),
                skin_rows: cloth.skin_rows,
                sim: ClothSim::new(rig),
                state,
                prev: pose.clone(),
                next: pose.clone(),
                start: pose.clone(),
                end: pose,
                skin_band: Vec::new(),
                skin_band_end: Vec::new(),
                scale: vec![T::ONE; rig_rows],
                ceiling,
                ceiling_report: CeilingReport::default(),
                reads,
                triangles: cloth.triangles,
            });
        }
        let before = layers.iter().map(|l| l.state.x.clone()).collect();
        Ok(Self { layers, before, skin, reader, candidates: Vec::new(), walls: Vec::new() })
    }

    /// The layers, inner first.
    pub fn layers(&self) -> &[Layer<T, C>] {
        &self.layers
    }

    /// The layers, inner first, for the caller to write their states and poses.
    pub fn layers_mut(&mut self) -> &mut [Layer<T, C>] {
        &mut self.layers
    }

    /// The first cloth whose backstop rows read the skin surface, if any: the cloth whose skin poses the surface.
    pub fn reader(&self) -> Option<usize> {
        self.reader
    }

    /// The skin surface's vertices at the start of the next window, to be written (`None` if no cloth reads the
    /// surface). [`Kernel::refit_prev`] must follow.
    pub fn prev_surface_mut(&mut self) -> Option<&mut [[T; 3]]> {
        self.skin.as_mut().map(Skin::prev_mut)
    }

    /// The skin surface's vertices at the end of the next window, to be written (`None` if no cloth reads the
    /// surface). [`Kernel::refit_next`] must follow.
    pub fn next_surface_mut(&mut self) -> Option<&mut [[T; 3]]> {
        self.skin.as_mut().map(Skin::next_mut)
    }

    /// The skin surface's vertices at the start of the next window.
    pub fn prev_surface(&self) -> Option<&[[T; 3]]> {
        self.skin.as_ref().map(|s| s.prev.vertices.as_slice())
    }

    /// The skin surface's vertices at the end of the next window.
    pub fn next_surface(&self) -> Option<&[[T; 3]]> {
        self.skin.as_ref().map(|s| s.next.vertices.as_slice())
    }

    /// Fits the hierarchy to the surface at the window's start, refusing a triangle of exactly no area.
    /// Every cloth's ceiling is refitted too.
    pub fn refit_prev(&mut self) -> Result<(), KernelError> {
        if let Some(skin) = &mut self.skin {
            skin.prev.refit(&skin.topology, &skin.bvh).map_err(surface_fault)?;
        }
        for layer in &mut self.layers {
            if let Some(c) = &mut layer.ceiling {
                let s = &mut c.surface;
                s.prev
                    .refit(&s.topology, &s.bvh)
                    .map_err(|error| KernelError::Pick { cloth: layer.name.clone(), error })?;
            }
        }
        Ok(())
    }

    /// Fits the hierarchy to the surface at the window's end, refusing a triangle of exactly no area. The step picks
    /// on it.
    /// Every cloth's ceiling is refitted too.
    pub fn refit_next(&mut self) -> Result<(), KernelError> {
        if let Some(skin) = &mut self.skin {
            skin.next.refit(&skin.topology, &skin.bvh).map_err(surface_fault)?;
        }
        for layer in &mut self.layers {
            if let Some(c) = &mut layer.ceiling {
                let s = &mut c.surface;
                s.next
                    .refit(&s.topology, &s.bvh)
                    .map_err(|error| KernelError::Pick { cloth: layer.name.clone(), error })?;
            }
        }
        Ok(())
    }

    /// Makes the end of the last window the start of the next: every layer's `next` and the surface's become `prev`.
    pub fn advance(&mut self) {
        for layer in &mut self.layers {
            core::mem::swap(&mut layer.prev, &mut layer.next);
            if let Some(c) = &mut layer.ceiling {
                c.surface.advance();
            }
        }
        if let Some(skin) = &mut self.skin {
            skin.advance();
        }
    }

    /// Steps every cloth, inner first, `count` substeps of 1/480 s from each layer's `prev` pose to its `next`. A
    /// cloth that reads an inner one gets that cloth's surface before the window and after it; a cloth that reads the
    /// skin gets the blend of the triangles of the skin surface nearest to its particles, picked on the surface at the
    /// window's end (refitted) from the particles at its start.
    pub fn step(&mut self, count: usize) -> Result<(), KernelError> {
        for (before, layer) in self.before.iter_mut().zip(&self.layers) {
            before.clone_from(&layer.state.x);
        }
        for i in 0..self.layers.len() {
            let (inner, rest) = self.layers.split_at_mut(i);
            let layer = &mut rest[0];
            let x = &self.before[i];
            let arrays = layer.sim.rig().arrays();
            let name = &layer.name;
            let pick = |error| KernelError::Pick { cloth: name.clone(), error };

            // The bands, picked on the surfaces at the window's end from the particles at its start.
            layer.skin_band.clear();
            layer.skin_band_end.clear();
            if let (Some(b), Some(skin)) = (&layer.skin_rows, &self.skin) {
                for (k, &row) in b.rows.iter().enumerate() {
                    let p = x[arrays.backstop_particle[row as usize] as usize];
                    skin.band(p, b.surface_triangles, &mut layer.hints[k], &mut self.candidates)
                        .ok_or_else(|| KernelError::NoSurface { cloth: name.clone() })?;
                    layer.skin_band.extend_from_slice(&self.candidates);
                    layer.skin_band_end.push(layer.skin_band.len());
                }
            }
            if let Some(c) = &mut layer.ceiling {
                c.band.clear();
                c.band_end.clear();
                let limit = c.surface.topology.triangles().len() as u32;
                for (j, &particle) in arrays.ceiling_particle.iter().enumerate() {
                    c.surface
                        .band(x[particle as usize], limit, &mut c.hints[j], &mut self.candidates)
                        .ok_or_else(|| KernelError::NoSurface { cloth: name.clone() })?;
                    c.band.extend_from_slice(&self.candidates);
                    c.band_end.push(c.band.len());
                }
            }

            // The window's two poses: the start on the surfaces and inner cloths before the window, the end after it.
            for end in [false, true] {
                let pose = if end { &mut layer.end } else { &mut layer.start };
                pose.clone_from(if end { &layer.next } else { &layer.prev });
                layer.scale.iter_mut().for_each(|s| *s = T::ONE);
                if let Some(c) = &mut layer.ceiling {
                    for (j, &particle) in arrays.ceiling_particle.iter().enumerate() {
                        let p = x[particle as usize];
                        let (qb, nb) = match c.under[j] {
                            Under::Skin(k) => {
                                let Some(skin) = self.skin.as_mut() else {
                                    return Err(KernelError::NoSurface { cloth: name.clone() });
                                };
                                let from = if k == 0 { 0 } else { layer.skin_band_end[k - 1] };
                                let band = &layer.skin_band[from..layer.skin_band_end[k]];
                                skin.plane(end, layer.normal_set, band, T::ZERO, p, &mut self.walls)
                                    .map_err(pick)?
                            }
                            Under::Sim(r, k) => {
                                let read = &layer.reads[r];
                                let below =
                                    if end { &inner[read.below].state.x } else { &self.before[read.below] };
                                plane_on(read, k, below, T::ZERO, name, &inner[read.below].name)?
                            }
                        };
                        let from = if j == 0 { 0 } else { c.band_end[j - 1] };
                        let band = &c.band[from..c.band_end[j]];
                        let (qc, nc) =
                            c.surface.plane(end, 0, band, T::ZERO, p, &mut self.walls).map_err(pick)?;
                        let k =
                            pinch_share(qb, nb, c.under_standoff[j], qc, nc, arrays.ceiling_standoff_m[j]);
                        c.share[j] = k;
                        layer.scale[c.row[j] as usize] = k;
                    }
                    if end {
                        layer.ceiling_report = CeilingReport {
                            pinched: c.share.iter().filter(|&&k| k < T::ONE).count() as u32,
                            no_room: c.share.iter().filter(|&&k| k <= T::ZERO).count() as u32,
                        };
                    }
                }
                if let (Some(b), Some(skin)) = (&layer.skin_rows, &mut self.skin) {
                    for (k, &row) in b.rows.iter().enumerate() {
                        let p = x[arrays.backstop_particle[row as usize] as usize];
                        let from = if k == 0 { 0 } else { layer.skin_band_end[k - 1] };
                        let band = &layer.skin_band[from..layer.skin_band_end[k]];
                        let standoff = b.standoff[k] * layer.scale[row as usize];
                        let (point, normal) = skin
                            .plane(end, layer.normal_set, band, standoff, p, &mut self.walls)
                            .map_err(pick)?;
                        pose.backstop_position[row as usize] = point;
                        pose.backstop_normal[row as usize] = normal;
                    }
                }
                for read in &layer.reads {
                    let below = if end { &inner[read.below].state.x } else { &self.before[read.below] };
                    for k in 0..read.rows.len() {
                        let row = read.rows[k] as usize;
                        let standoff = read.standoff[k] * layer.scale[row];
                        let (point, normal) =
                            plane_on(read, k, below, standoff, name, &inner[read.below].name)?;
                        pose.backstop_position[row] = point;
                        pose.backstop_normal[row] = normal;
                    }
                }
                if let Some(c) = &mut layer.ceiling {
                    for (j, &particle) in arrays.ceiling_particle.iter().enumerate() {
                        let from = if j == 0 { 0 } else { c.band_end[j - 1] };
                        let band = &c.band[from..c.band_end[j]];
                        let standoff = arrays.ceiling_standoff_m[j] * c.share[j];
                        let (point, normal) = c
                            .surface
                            .plane(end, 0, band, standoff, x[particle as usize], &mut self.walls)
                            .map_err(pick)?;
                        pose.ceiling_position[j] = point;
                        pose.ceiling_normal[j] = normal;
                    }
                }
            }
            layer.sim.step_substeps(&mut layer.state, &layer.start, &layer.end, count)?;
        }
        Ok(())
    }
}

/// The plane of row `k` of `read` on the inner cloth's positions `x`, at `standoff`.
fn plane_on<T: Real>(
    read: &Read<T>,
    k: usize,
    x: &[[T; 3]],
    standoff: T,
    cloth: &str,
    below: &str,
) -> Result<([T; 3], [T; 3]), KernelError> {
    let [a, b, c] = read.corners[k].map(|i| x[i as usize]);
    triangle_plane(a, b, c, read.weights[k], standoff)
        .ok_or_else(|| KernelError::Surface { cloth: cloth.to_owned(), below: below.to_owned() })
}

/// A cloth's ceiling, built: each row's backstop row and its standoff, and the surface. Refuses ceiling rows with no
/// surface, or a surface whose triangles name a vertex it does not have or one vertex twice.
fn ceiling_of<T: Real>(
    name: &str,
    a: &RigArrays<T>,
    skin_rows: Option<&SkinRows<T>>,
    sim_rows: &[SimRead<T>],
    input: Option<CeilingInput<T>>,
) -> Result<Option<Ceiling<T>>, KernelError> {
    if a.ceiling_particle.is_empty() {
        return Ok(None);
    }
    let refuse = |rule, detail: String| KernelError::Rig(RigError { cloth: name.to_owned(), rule, detail });
    let Some(input) = input.filter(|c| !c.triangles.is_empty()) else {
        return Err(refuse(
            RigRule::CeilingSurfaceMissing,
            format!("{} particles have a ceiling, and its surface has no triangle", a.ceiling_particle.len()),
        ));
    };
    let vertices = input.rest.len();
    for t in &input.triangles {
        if let Some(&v) = t.iter().find(|&&v| v as usize >= vertices) {
            return Err(refuse(
                RigRule::IndexOutOfRange,
                format!("ceiling_surface_triangle names vertex {v}, but there are {vertices}"),
            ));
        }
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            return Err(refuse(
                RigRule::DegenerateConstraint,
                "a ceiling surface triangle names one vertex twice".into(),
            ));
        }
    }
    let mut inner: Vec<u32> = sim_rows.iter().map(|r| r.cloth).collect();
    inner.sort_unstable();
    inner.dedup();
    let (mut row, mut under, mut under_standoff) = (Vec::new(), Vec::new(), Vec::new());
    // The rig gives every free particle a backstop row when it gives any one, and refuses ceiling rows without a
    // backstop; a backstop row that is neither a skin row nor a sim row is refused here.
    for &particle in &a.ceiling_particle {
        let Some(r) = a.backstop_particle.iter().position(|&b| b == particle) else {
            return Err(refuse(
                RigRule::CeilingWithoutBackstop,
                format!("ceiling particle {particle} has no backstop row"),
            ));
        };
        let skin =
            skin_rows.and_then(|b| b.rows.iter().position(|&x| x as usize == r).map(|k| (k, b.standoff[k])));
        let (source, standoff) = match skin {
            Some((k, s)) => (Under::Skin(k), s),
            None => {
                let Some(read) = sim_rows.iter().find(|s| s.row as usize == r) else {
                    return Err(refuse(
                        RigRule::CeilingWithoutBackstop,
                        format!(
                            "ceiling particle {particle}'s backstop row {r} reads neither the skin nor a cloth"
                        ),
                    ));
                };
                // The read and the row in it, as `Kernel::new` groups the sim rows.
                let at = inner.partition_point(|&c| c < read.cloth);
                let k = sim_rows
                    .iter()
                    .filter(|s| s.cloth == read.cloth)
                    .take_while(|s| s.row as usize != r)
                    .count();
                (Under::Sim(at, k), read.standoff)
            }
        };
        row.push(r as u32);
        under.push(source);
        under_standoff.push(standoff);
    }
    let rows = a.ceiling_particle.len();
    let count = input.triangles.len() as u32;
    let surface = Skin::new(input.triangles, &input.rest, input.pick_band, input.normal_area_min, &[count]);
    Ok(Some(Ceiling {
        surface,
        row,
        under,
        under_standoff,
        hints: vec![None; rows],
        share: vec![T::ONE; rows],
        band: Vec::new(),
        band_end: Vec::new(),
    }))
}

fn surface_fault(error: SurfaceError) -> KernelError {
    KernelError::Pick { cloth: "surface".to_owned(), error }
}
