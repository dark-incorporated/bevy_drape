//! The cloths of one character, stepped together, inner first.
//!
//! A cape over a simulated skirt cannot take the skirt's surface from the skin: the skirt moves. So the cloths
//! of a file (in the order the file lists them, inner first) are one stack. A backstop row that names an inner
//! cloth (`backstop.sim`) reads a triangle of that cloth's proxy at the start of the stepped window (before the
//! inner cloth stepped) and at its end (after), and the stack puts the row's surface point and normal into the
//! window's two poses in place of the skinned ones. The step is unchanged: it still sees only a pose. This is
//! `golem_blender.dressing.xpbd.stack.ClothStack`, without the batch axis.

use crate::export::FileCloth;
use crate::pose::Pose;
use crate::rig::{Rig, RigError};
use crate::skin::{self, SkinError, Skinning};
use crate::step::{ClothSim, State, StepError};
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

    /// The body's pose at the end of the last window the layer stepped: the pins' targets, the backstop surface
    /// and the colliders as the cloth saw them. (A backstop row that reads a cloth below holds the value the
    /// pose layer wrote, not the one the stack read.)
    pub fn pose(&self) -> &Pose<f32> {
        &self.prev
    }
}

/// The cloths of a character in stepping order.
#[derive(Debug, Clone)]
pub struct ClothStack {
    layers: Vec<Layer>,
    before: Vec<Vec<[f32; 3]>>,
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The point and unit normal of the triangle `corners` on the positions `x`, the point moved out along the
/// normal by `standoff`; `None` for a triangle of zero area.
fn surface(
    x: &[[f32; 3]],
    corners: [u32; 3],
    share: [f32; 3],
    standoff: f32,
) -> Option<([f32; 3], [f32; 3])> {
    let [a, b, c] = corners.map(|i| x[i as usize]);
    let n = cross([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
    let length = ((n[0] * n[0] + n[1] * n[1]) + n[2] * n[2]).sqrt();
    if length > 0.0 {
        let normal = [n[0] / length, n[1] / length, n[2] / length];
        let point = core::array::from_fn(|k| {
            ((share[0] * a[k] + share[1] * b[k]) + share[2] * c[k]) + standoff * normal[k]
        });
        Some((point, normal))
    } else {
        None
    }
}

impl ClothStack {
    /// Compiles the cloths of a file, in the file's order. Every cloth starts at its rest positions (use
    /// [`ClothStack::place`] to put them on a pose).
    pub fn new(cloths: Vec<FileCloth>) -> Result<Self, ClothError> {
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
        Ok(Self { layers, before })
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
        for (before, layer) in self.before.iter_mut().zip(&self.layers) {
            before.clone_from(&layer.state.x);
        }
        Ok(())
    }

    /// Steps every cloth, inner first, `count` substeps of 1/480 s from the last pose to the one `mats` give. A
    /// cloth that reads an inner one gets that cloth's surface before the window and after it.
    pub fn step(&mut self, mats: &[&[Skinning]], joints: &[usize], count: usize) -> Result<(), ClothError> {
        self.check_joints(mats, joints)?;
        for (before, layer) in self.before.iter_mut().zip(&self.layers) {
            before.clone_from(&layer.state.x);
        }
        for (i, mats) in mats.iter().enumerate() {
            let (inner, rest) = self.layers.split_at_mut(i);
            let layer = &mut rest[0];
            skin::pose_layer(&layer.cloth, &layer.sim.rig().arrays().rest, mats, &mut layer.next)?;
            if layer.reads.is_empty() {
                layer.sim.step_substeps(&mut layer.state, &layer.prev, &layer.next, count)?;
            } else {
                layer.start.clone_from(&layer.prev);
                layer.end.clone_from(&layer.next);
                for read in &layer.reads {
                    for (pose, x) in [
                        (&mut layer.start, &self.before[read.below]),
                        (&mut layer.end, &inner[read.below].state.x),
                    ] {
                        for k in 0..read.rows.len() {
                            let Some((point, normal)) =
                                surface(x, read.corners[k], read.weights[k], read.standoff[k])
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
        Ok(())
    }
}
