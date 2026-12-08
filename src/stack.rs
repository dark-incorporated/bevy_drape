//! The cloths of one character, stepped together, inner first: the game's stack, from a file's arrays and a
//! skeleton's skinning matrices.
//!
//! The step itself is [`crate::kernel::Kernel`], generic over `f32` and `f64` and free of the engine; this module is
//! what a file and a skeleton add to it: the file's cloths and skin surface in the kernel's terms, and the
//! [`skin`] pose layer in `f32` that makes each window's poses from the matrices. A backstop row that
//! names an inner cloth reads a triangle of that cloth's proxy at the start of the stepped window and at its end; a row
//! on the skin reads the triangles of the skin surface nearest its particle ([`crate::surface`]). This is
//! `golem_blender.dressing.xpbd.stack.ClothStack`, without the batch axis.

use crate::export::{FileCloth, SkinSurface};
use crate::kernel::{CeilingInput, ClothInput, Kernel, KernelError, SimRead, SkinRows, SurfaceInput};
use crate::skin::{self, SkinError, Skinning};
use core::fmt;

/// Why a stack cannot be built or stepped.
#[derive(Debug, Clone, PartialEq)]
pub enum ClothError {
    /// The cloths do not compile, or the kernel refused a frame.
    Kernel(KernelError),
    /// The skinning matrices of a frame do not make a pose.
    Skin(SkinError),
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
            Self::Kernel(e) => e.fmt(f),
            Self::Skin(e) => e.fmt(f),
            Self::Joints { cloth, detail } => {
                write!(f, "cloth {cloth:?}: skinning matrices do not fit: {detail}")
            }
        }
    }
}

impl std::error::Error for ClothError {}

impl From<KernelError> for ClothError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}
impl From<SkinError> for ClothError {
    fn from(e: SkinError) -> Self {
        Self::Skin(e)
    }
}

/// One cloth of the game's stack: the file's arrays, its compiled step, its state and its poses.
pub type Layer = crate::kernel::Layer<f32, FileCloth>;

/// The cloths of a character in stepping order.
#[derive(Debug, Clone)]
pub struct ClothStack {
    kernel: Kernel<f32, FileCloth>,
    /// The file's skin surface, which the skinning matrices pose.
    surface: Option<SkinSurface>,
}

/// The cloth for the kernel. A ceiling picks with the skin surface's band and area (`pick`): the reader refuses a
/// ceiling in a file with no skin surface.
fn input(cloth: FileCloth, pick: Option<(f32, f32)>) -> ClothInput<f32, FileCloth> {
    ClothInput {
        name: cloth.name.clone(),
        rig: cloth.rig.clone(),
        triangles: cloth.triangles.clone(),
        skin_rows: cloth.backstop.as_ref().map(|b| SkinRows {
            surface_triangles: b.surface_triangles,
            rows: b.rows.clone(),
            standoff: b.standoff.clone(),
        }),
        sim_rows: cloth
            .sim_rows
            .iter()
            .map(|r| SimRead {
                row: r.row,
                cloth: r.cloth,
                triangle: r.triangle,
                weights: r.weights,
                standoff: r.standoff,
            })
            .collect(),
        ceiling: cloth.ceiling.as_ref().zip(pick).map(|(c, (pick_band, normal_area_min))| CeilingInput {
            triangles: c.triangles.clone(),
            rest: c.position.clone(),
            pick_band,
            normal_area_min,
        }),
        cloth,
    }
}

impl ClothStack {
    /// Compiles the cloths of a file, in the file's order, and the skin surface their skin rows read. Every cloth
    /// starts at its rest positions (use [`ClothStack::place`] to put them on a pose).
    pub fn new(cloths: Vec<FileCloth>, surface: Option<SkinSurface>) -> Result<Self, ClothError> {
        let input_surface = surface.as_ref().map(|s| SurfaceInput {
            triangles: s.triangles.clone(),
            rest: s.position.clone(),
            pick_band: s.pick_band,
            normal_area_min: s.normal_area_min,
        });
        let pick = surface.as_ref().map(|s| (s.pick_band, s.normal_area_min));
        let kernel = Kernel::new(cloths.into_iter().map(|c| input(c, pick)).collect(), input_surface)?;
        let surface = surface.filter(|_| kernel.reader().is_some());
        Ok(Self { kernel, surface })
    }

    /// The layers, inner first.
    pub fn layers(&self) -> &[Layer] {
        self.kernel.layers()
    }

    fn check_joints(&self, mats: &[&[Skinning]], joints: &[usize]) -> Result<(), ClothError> {
        let layers = self.kernel.layers();
        if mats.len() != layers.len() {
            return Err(ClothError::Joints {
                cloth: "file".to_owned(),
                detail: format!("{} lists of matrices for {} cloths", mats.len(), layers.len()),
            });
        }
        for ((layer, m), &want) in layers.iter().zip(mats).zip(joints) {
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
        for (layer, m) in self.kernel.layers_mut().iter_mut().zip(mats) {
            let rest = &layer.cloth.rig.rest;
            let source = layer.cloth.settled.as_deref().unwrap_or(rest);
            layer.state.x = skin::skin_particles(&layer.cloth, source, m);
            layer.state.v.iter_mut().for_each(|v| *v = [0.0; 3]);
            skin::pose_layer(&layer.cloth, rest, m, &mut layer.prev)?;
            if let Some((cloth, out)) = layer.prev_ceiling_mut() {
                skin::pose_ceiling(cloth, m, out)?;
            }
        }
        if let (Some(reader), Some(surface)) = (self.kernel.reader(), &self.surface)
            && let Some(out) = self.kernel.prev_surface_mut()
        {
            skin::pose_surface(surface, mats[reader], out)?;
        }
        self.kernel.refit_prev()?;
        Ok(())
    }

    /// Steps every cloth, inner first, `count` substeps of 1/480 s from the last pose to the one `mats` give. A
    /// cloth that reads an inner one gets that cloth's surface before the window and after it; a cloth that reads the
    /// skin gets the nearest triangle of the skin surface, picked on the surface at the window's end from the
    /// particles at its start.
    pub fn step(&mut self, mats: &[&[Skinning]], joints: &[usize], count: usize) -> Result<(), ClothError> {
        self.check_joints(mats, joints)?;
        if let (Some(reader), Some(surface)) = (self.kernel.reader(), &self.surface)
            && let Some(out) = self.kernel.next_surface_mut()
        {
            skin::pose_surface(surface, mats[reader], out)?;
        }
        for (layer, m) in self.kernel.layers_mut().iter_mut().zip(mats) {
            skin::pose_layer(&layer.cloth, &layer.cloth.rig.rest, m, &mut layer.next)?;
            if let Some((cloth, out)) = layer.next_ceiling_mut() {
                skin::pose_ceiling(cloth, m, out)?;
            }
        }
        self.kernel.refit_next()?;
        self.kernel.step(count)?;
        self.kernel.advance();
        Ok(())
    }
}
