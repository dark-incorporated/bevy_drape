//! The cloths of one character, stepped together, inner first.
//!
//! A cape over a simulated skirt cannot take the skirt's surface from the skin: the skirt moves. So the cloths
//! of a file (in the order the file lists them, inner first) are one stack. A backstop row that names an inner
//! cloth (`backstop.sim`) reads a triangle of that cloth's proxy at the start of the stepped window (before the
//! inner cloth stepped) and at its end (after). A backstop row on the skin reads the nearest triangle of the skin
//! surface to its particle, picked at each window (`crate::surface`). The stack puts the rows' surface points and
//! normals into the window's two poses. The step is unchanged: it still sees only a pose. This is
//! `golem_blender.dressing.xpbd.stack.ClothStack`, without the batch axis.

use crate::export::{FileCloth, SkinSurface};
use crate::pose::{Pose, triangle_plane};
use crate::rig::{Rig, RigError};
use crate::skin::{self, SkinError, Skinning};
use crate::step::{ClothSim, State, StepError};
use crate::surface::{self, Bvh, Posed, SurfaceError, Topology};
use core::fmt;

/// Why a stack cannot be built or stepped.
#[derive(Debug, Clone, PartialEq)]
pub enum ClothError {
    /// A cloth's arrays are not a rig the step accepts.
    Rig(RigError),
    /// The skinning matrices of a frame do not make a pose.
    Skin(SkinError),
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
    /// The matrices given are not one list per cloth of the stack, or one skinning matrix per joint of its skin.
    Joints {
        /// The cloth.
        cloth: String,
        /// What was wrong.
        detail: String,
    },
}

impl fmt::Display for ClothError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rig(e) => e.fmt(f),
            Self::Skin(e) => e.fmt(f),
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
            Self::Joints { cloth, detail } => {
                write!(f, "cloth {cloth:?}: skinning matrices do not fit: {detail}")
            }
        }
    }
}

impl std::error::Error for ClothError {}

impl From<RigError> for ClothError {
    fn from(e: RigError) -> Self {
        Self::Rig(e)
    }
}
impl From<SkinError> for ClothError {
    fn from(e: SkinError) -> Self {
        Self::Skin(e)
    }
}
impl From<StepError> for ClothError {
    fn from(e: StepError) -> Self {
        Self::Step(e)
    }
}

/// The backstop rows of one cloth that read one inner cloth.
#[derive(Debug, Clone)]
struct Read {
    below: usize,
    rows: Vec<u32>,
    corners: Vec<[u32; 3]>,
    weights: Vec<[f32; 3]>,
    standoff: Vec<f32>,
}

/// One cloth of the stack: the file's arrays, its compiled step, its state and its poses.
#[derive(Debug, Clone)]
pub struct Layer {
    /// What the file says about the cloth.
    pub cloth: FileCloth,
    sim: ClothSim<f32>,
    /// The triangle each skin row picked last window, tried first in the next (the answer does not depend on it).
    hints: Vec<Option<u32>>,
    /// Positions and velocities of the particles.
    pub state: State<f32>,
    /// The body's pose at the end of the last window (the start of the next).
    prev: Pose<f32>,
    next: Pose<f32>,
    start: Pose<f32>,
    end: Pose<f32>,
    reads: Vec<Read>,
}

impl Layer {
    /// The rig the layer steps.
    pub fn rig(&self) -> &Rig<f32> {
        self.sim.rig()
    }

    /// The two poses the step saw in the last window, backstop planes in: at the window's start and at its end. Before
    /// the first step, both are at the origin.
    pub fn window(&self) -> (&Pose<f32>, &Pose<f32>) {
        (&self.start, &self.end)
    }

    /// The body's pose at the end of the last window the layer stepped: the pins' targets, the backstop surface
    /// and the colliders as the cloth saw them. (Its backstop rows are not set: the stack puts the planes it picked or
    /// read into copies of the pose, which [`Layer::window`] gives.)
    pub fn pose(&self) -> &Pose<f32> {
        &self.prev
    }
}

/// The skin surface of the file, posed at the two ends of a window.
#[derive(Debug, Clone)]
struct Skin {
    file: SkinSurface,
    topology: Topology,
    bvh: Bvh,
    prev: Posed<f32>,
    next: Posed<f32>,
    /// The first cloth that reads it: its matrices pose the surface (every reading cloth is on the surface's skin).
    reader: usize,
}

/// The cloths of a character in stepping order.
#[derive(Debug, Clone)]
pub struct ClothStack {
    layers: Vec<Layer>,
    before: Vec<Vec<[f32; 3]>>,
    skin: Option<Skin>,
    /// A row's candidates while its plane is made.
    candidates: Vec<surface::Candidate<f32>>,
}

impl ClothStack {
    /// Compiles the cloths of a file, in the file's order, and the skin surface their skin rows read. Every cloth
    /// starts at its rest positions (use [`ClothStack::place`] to put them on a pose).
    pub fn new(cloths: Vec<FileCloth>, surface: Option<SkinSurface>) -> Result<Self, ClothError> {
        let reader = cloths.iter().position(|c| c.backstop.is_some());
        let skin = match (reader, surface) {
            (Some(reader), Some(file)) if !file.triangles.is_empty() => {
                let topology = Topology::new(file.triangles.clone(), file.position.len());
                let bvh = Bvh::build(&topology, &file.position);
                let posed = Posed::new(file.position.len(), &bvh);
                Some(Skin { file, topology, bvh, prev: posed.clone(), next: posed, reader })
            }
            (Some(reader), _) => return Err(ClothError::NoSurface { cloth: cloths[reader].name.clone() }),
            (None, _) => None,
        };
        let mut layers: Vec<Layer> = Vec::with_capacity(cloths.len());
        for cloth in cloths {
            let rig = Rig::new(cloth.rig.clone())?;
            let state = State::at_rest(&rig);
            let pose = Pose::zeros(&rig);
            let mut reads: Vec<Read> = Vec::new();
            let mut inner: Vec<u32> = cloth.sim_rows.iter().map(|r| r.cloth).collect();
            inner.sort_unstable();
            inner.dedup();
            for below in inner {
                let rows: Vec<&crate::export::SimRow> =
                    cloth.sim_rows.iter().filter(|r| r.cloth == below).collect();
                let triangles = &layers[below as usize].cloth.triangles;
                reads.push(Read {
                    below: below as usize,
                    rows: rows.iter().map(|r| r.row).collect(),
                    corners: rows.iter().map(|r| triangles[r.triangle as usize]).collect(),
                    weights: rows.iter().map(|r| r.weights).collect(),
                    standoff: rows.iter().map(|r| r.standoff).collect(),
                });
            }
            layers.push(Layer {
                hints: vec![None; cloth.backstop.as_ref().map_or(0, |b| b.rows.len())],
                sim: ClothSim::new(rig),
                state,
                prev: pose.clone(),
                next: pose.clone(),
                start: pose.clone(),
                end: pose,
                reads,
                cloth,
            });
        }
        let before = layers.iter().map(|l| l.state.x.clone()).collect();
        Ok(Self { layers, before, skin, candidates: Vec::new() })
    }

    /// The layers, inner first.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn check_joints(&self, mats: &[&[Skinning]], joints: &[usize]) -> Result<(), ClothError> {
        if mats.len() != self.layers.len() {
            return Err(ClothError::Joints {
                cloth: "file".to_owned(),
                detail: format!("{} lists of matrices for {} cloths", mats.len(), self.layers.len()),
            });
        }
        for ((layer, m), &want) in self.layers.iter().zip(mats).zip(joints) {
            if m.len() != want {
                return Err(ClothError::Joints {
                    cloth: layer.cloth.name.clone(),
                    detail: format!("{} matrices, its skin has {want} joints", m.len()),
                });
            }
        }
        Ok(())
    }

    /// Puts every cloth on the pose `mats` (one list of skinning matrices per cloth, one matrix per joint of its
    /// skin): the settled positions (the rest ones if the file has none) carried by the particles' own skin
    /// weights, at rest. `joints` is each cloth's joint count.
    pub fn place(&mut self, mats: &[&[Skinning]], joints: &[usize]) -> Result<(), ClothError> {
        self.check_joints(mats, joints)?;
        for (layer, m) in self.layers.iter_mut().zip(mats) {
            let rest = &layer.sim.rig().arrays().rest;
            let source = layer.cloth.settled.as_deref().unwrap_or(rest);
            layer.state.x = skin::skin_particles(&layer.cloth, source, m);
            layer.state.v.iter_mut().for_each(|v| *v = [0.0; 3]);
            skin::pose_layer(&layer.cloth, rest, m, &mut layer.prev)?;
        }
        if let Some(skin) = &mut self.skin {
            skin::pose_surface(&skin.file, mats[skin.reader], &mut skin.prev.vertices)?;
            skin.prev
                .refit(&skin.topology, &skin.bvh)
                .map_err(|error| ClothError::Pick { cloth: "surface".to_owned(), error })?;
        }
        for (before, layer) in self.before.iter_mut().zip(&self.layers) {
            before.clone_from(&layer.state.x);
        }
        Ok(())
    }

    /// Steps every cloth, inner first, `count` substeps of 1/480 s from the last pose to the one `mats` give. A
    /// cloth that reads an inner one gets that cloth's surface before the window and after it; a cloth that reads the
    /// skin gets the nearest triangle of the skin surface, picked on the surface at the window's end from the
    /// particles at its start.
    pub fn step(&mut self, mats: &[&[Skinning]], joints: &[usize], count: usize) -> Result<(), ClothError> {
        self.check_joints(mats, joints)?;
        for (before, layer) in self.before.iter_mut().zip(&self.layers) {
            before.clone_from(&layer.state.x);
        }
        if let Some(skin) = &mut self.skin {
            skin::pose_surface(&skin.file, mats[skin.reader], &mut skin.next.vertices)?;
            skin.next
                .refit(&skin.topology, &skin.bvh)
                .map_err(|error| ClothError::Pick { cloth: "surface".to_owned(), error })?;
        }
        for (i, mats) in mats.iter().enumerate() {
            let (inner, rest) = self.layers.split_at_mut(i);
            let layer = &mut rest[0];
            skin::pose_layer(&layer.cloth, &layer.sim.rig().arrays().rest, mats, &mut layer.next)?;
            {
                layer.start.clone_from(&layer.prev);
                layer.end.clone_from(&layer.next);
                if let (Some(b), Some(skin)) = (&layer.cloth.backstop, &self.skin) {
                    let arrays = layer.sim.rig().arrays();
                    for (k, &row) in b.rows.iter().enumerate() {
                        let p = self.before[i][arrays.backstop_particle[row as usize] as usize];
                        let hint = layer.hints[k];
                        let nearest = surface::band(
                            &skin.topology,
                            &skin.bvh,
                            &skin.next,
                            p,
                            skin.file.pick_band,
                            b.surface_triangles,
                            hint,
                            &mut self.candidates,
                        );
                        let Some(face) = nearest else {
                            return Err(ClothError::NoSurface { cloth: layer.cloth.name.clone() });
                        };
                        layer.hints[k] = Some(face);
                        let area = skin.file.normal_area_min;
                        let fault = |error| ClothError::Pick { cloth: layer.cloth.name.clone(), error };
                        let standoff = b.standoff[k];
                        let (point, normal) = surface::blend_plane(
                            &skin.topology,
                            &skin.prev.vertices,
                            &self.candidates,
                            b.surface_triangles,
                            standoff,
                            area,
                        )
                        .map_err(fault)?;
                        layer.start.backstop_position[row as usize] = point;
                        layer.start.backstop_normal[row as usize] = normal;
                        let (point, normal) = surface::blend_plane(
                            &skin.topology,
                            &skin.next.vertices,
                            &self.candidates,
                            b.surface_triangles,
                            standoff,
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
                                return Err(ClothError::Surface {
                                    cloth: layer.cloth.name.clone(),
                                    below: inner[read.below].cloth.name.clone(),
                                });
                            };
                            pose.backstop_position[read.rows[k] as usize] = point;
                            pose.backstop_normal[read.rows[k] as usize] = normal;
                        }
                    }
                }
                layer.sim.step_substeps(&mut layer.state, &layer.start, &layer.end, count)?;
            }
            core::mem::swap(&mut layer.prev, &mut layer.next);
        }
        if let Some(skin) = &mut self.skin {
            core::mem::swap(&mut skin.prev, &mut skin.next);
        }
        Ok(())
    }
}
