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

use crate::pose::{Pose, triangle_plane};
use crate::real::Real;
use crate::rig::{Rig, RigArrays, RigError};
use crate::step::{ClothSim, State, StepError};
use crate::surface::{self, Bvh, Normals, Posed, SurfaceError, Topology};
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
}

/// The skin surface, posed at the two ends of a window.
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
                let topology = Topology::new(file.triangles, file.rest.len());
                let bvh = Bvh::build(&topology, &file.rest);
                let posed = Posed::new(file.rest.len(), &bvh);
                let normals: Vec<Normals<T>> =
                    limits.iter().map(|&limit| Normals::new(file.rest.len(), limit)).collect();
                Some(Skin {
                    pick_band: file.pick_band,
                    normal_area_min: file.normal_area_min,
                    topology,
                    bvh,
                    prev: posed.clone(),
                    next: posed,
                    prev_normals: normals.clone(),
                    next_normals: normals,
                })
            }
            (Some(reader), _) => return Err(KernelError::NoSurface { cloth: cloths[reader].name.clone() }),
            (None, _) => None,
        };
        let mut layers: Vec<Layer<T, C>> = Vec::with_capacity(cloths.len());
        for cloth in cloths {
            let rig = Rig::new(cloth.rig)?;
            let state = State::at_rest(&rig);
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
        self.skin.as_mut().map(|s| {
            s.prev_normals.iter_mut().for_each(Normals::clear);
            s.prev.vertices.as_mut_slice()
        })
    }

    /// The skin surface's vertices at the end of the next window, to be written (`None` if no cloth reads the
    /// surface). [`Kernel::refit_next`] must follow.
    pub fn next_surface_mut(&mut self) -> Option<&mut [[T; 3]]> {
        self.skin.as_mut().map(|s| {
            s.next_normals.iter_mut().for_each(Normals::clear);
            s.next.vertices.as_mut_slice()
        })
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
    pub fn refit_prev(&mut self) -> Result<(), KernelError> {
        match &mut self.skin {
            Some(skin) => skin.prev.refit(&skin.topology, &skin.bvh).map_err(surface_fault),
            None => Ok(()),
        }
    }

    /// Fits the hierarchy to the surface at the window's end, refusing a triangle of exactly no area. The step picks
    /// on it.
    pub fn refit_next(&mut self) -> Result<(), KernelError> {
        match &mut self.skin {
            Some(skin) => skin.next.refit(&skin.topology, &skin.bvh).map_err(surface_fault),
            None => Ok(()),
        }
    }

    /// Makes the end of the last window the start of the next: every layer's `next` and the surface's become `prev`.
    pub fn advance(&mut self) {
        for layer in &mut self.layers {
            core::mem::swap(&mut layer.prev, &mut layer.next);
        }
        if let Some(skin) = &mut self.skin {
            core::mem::swap(&mut skin.prev, &mut skin.next);
            core::mem::swap(&mut skin.prev_normals, &mut skin.next_normals);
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
            layer.start.clone_from(&layer.prev);
            layer.end.clone_from(&layer.next);
            if let (Some(b), Some(skin)) = (&layer.skin_rows, &mut self.skin) {
                let arrays = layer.sim.rig().arrays();
                let set = layer.normal_set;
                for (k, &row) in b.rows.iter().enumerate() {
                    let p = self.before[i][arrays.backstop_particle[row as usize] as usize];
                    let hint = layer.hints[k];
                    let nearest = surface::band(
                        &skin.topology,
                        &skin.bvh,
                        &skin.next,
                        p,
                        skin.pick_band,
                        b.surface_triangles,
                        hint,
                        &mut self.candidates,
                    );
                    let Some(face) = nearest else {
                        return Err(KernelError::NoSurface { cloth: layer.name.clone() });
                    };
                    layer.hints[k] = Some(face);
                    let area = skin.normal_area_min;
                    let fault = |error| KernelError::Pick { cloth: layer.name.clone(), error };
                    let standoff = b.standoff[k];
                    let (point, normal) = surface::blend_plane_kept(
                        &skin.topology,
                        &skin.prev.vertices,
                        &mut skin.prev_normals[set],
                        &self.candidates,
                        standoff,
                        p,
                        &mut self.walls,
                        area,
                    )
                    .map_err(fault)?;
                    layer.start.backstop_position[row as usize] = point;
                    layer.start.backstop_normal[row as usize] = normal;
                    let (point, normal) = surface::blend_plane_kept(
                        &skin.topology,
                        &skin.next.vertices,
                        &mut skin.next_normals[set],
                        &self.candidates,
                        standoff,
                        p,
                        &mut self.walls,
                        area,
                    )
                    .map_err(fault)?;
                    layer.end.backstop_position[row as usize] = point;
                    layer.end.backstop_normal[row as usize] = normal;
                }
            }
            for read in &layer.reads {
                for (pose, x) in [
                    (&mut layer.start, &self.before[read.below]),
                    (&mut layer.end, &inner[read.below].state.x),
                ] {
                    for k in 0..read.rows.len() {
                        let [a, b, c] = read.corners[k].map(|i| x[i as usize]);
                        let Some((point, normal)) =
                            triangle_plane(a, b, c, read.weights[k], read.standoff[k])
                        else {
                            return Err(KernelError::Surface {
                                cloth: layer.name.clone(),
                                below: inner[read.below].name.clone(),
                            });
                        };
                        pose.backstop_position[read.rows[k] as usize] = point;
                        pose.backstop_normal[read.rows[k] as usize] = normal;
                    }
                }
            }
            layer.sim.step_substeps(&mut layer.state, &layer.start, &layer.end, count)?;
        }
        Ok(())
    }
}

fn surface_fault(error: SurfaceError) -> KernelError {
    KernelError::Pick { cloth: "surface".to_owned(), error }
}
