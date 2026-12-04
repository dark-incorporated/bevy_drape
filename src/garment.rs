//! The garment's render mesh, written by the CPU from the cloth every frame.
//!
//! Each vertex of the mesh has a row in the file's `binding`: a particle (the vertex is the particle), or a
//! triangle of the proxy (the vertex sits at barycentric coordinates in it, `offset` along its unit normal), or
//! nothing (the vertex keeps its own skin weights, which the CPU applies here because the mesh no longer carries
//! a [`SkinnedMesh`](bevy::mesh::skinning::SkinnedMesh)). The written positions are in the mesh entity's own space.
//! Normals and tangents turn with the cloth: each vertex's normal is the authored one rotated by the rotation that
//! takes its rest face-normal sum to its current one, so a seam the artist left hard stays hard.

use crate::export::NONE;
use crate::skin::{self, Skinning};
use crate::stack::Layer;
use bevy::asset::Handle;
use bevy::math::{Mat4, Quat, Vec3};
use bevy::mesh::{Indices, Mesh, PrimitiveTopology, VertexAttributeValues};

/// What the runtime keeps of one garment.
#[derive(Debug)]
pub struct Garment {
    /// The instance's own copy of the mesh asset, which the runtime writes.
    pub handle: Handle<Mesh>,
    rest_positions: Vec<[f32; 3]>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    triangles: Vec<[u32; 3]>,
    rest_normals: Option<Vec<[f32; 3]>>,
    rest_sums: Vec<Vec3>,
    rest_tangents: Option<Vec<[f32; 4]>>,
    world: Vec<[f32; 3]>,
    local: Vec<[f32; 3]>,
    sums: Vec<Vec3>,
}

fn face_sums(positions: &[[f32; 3]], triangles: &[[u32; 3]], out: &mut [Vec3]) {
    out.fill(Vec3::ZERO);
    for t in triangles {
        let [a, b, c] = t.map(|i| Vec3::from_array(positions[i as usize]));
        let n = (b - a).cross(c - a);
        for i in t {
            out[*i as usize] += n;
        }
    }
}

fn float3<'a>(
    mesh: &'a Mesh,
    id: bevy::mesh::MeshVertexAttribute,
    what: &str,
) -> Result<&'a Vec<[f32; 3]>, String> {
    match mesh.attribute(id) {
        Some(VertexAttributeValues::Float32x3(v)) => Ok(v),
        other => Err(format!(
            "the garment's {what} is {:?}, expected Float32x3",
            other.map(|v| v.enum_variant_name())
        )),
    }
}

impl Garment {
    /// Takes what the runtime needs from the garment's mesh, which must be a skinned triangle list with `vertices`
    /// vertices (the rows of the file's binding).
    pub fn from_mesh(mesh: &Mesh, handle: Handle<Mesh>, vertices: usize) -> Result<Self, String> {
        if mesh.primitive_topology() != PrimitiveTopology::TriangleList {
            return Err(format!(
                "the garment's topology is {:?}, expected TriangleList",
                mesh.primitive_topology()
            ));
        }
        let rest_positions = float3(mesh, Mesh::ATTRIBUTE_POSITION, "POSITION")?.clone();
        if rest_positions.len() != vertices {
            return Err(format!(
                "the garment has {} vertices, the binding has {vertices} rows",
                rest_positions.len()
            ));
        }
        let joints = match mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX) {
            Some(VertexAttributeValues::Uint16x4(v)) => v.clone(),
            _ => return Err("the garment has no JOINTS_0 as Uint16x4".to_owned()),
        };
        let weights = match mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT) {
            Some(VertexAttributeValues::Float32x4(v)) => v.clone(),
            _ => return Err("the garment has no WEIGHTS_0 as Float32x4".to_owned()),
        };
        let wide: Vec<u32> = match mesh.indices() {
            Some(Indices::U16(v)) => v.iter().map(|&i| u32::from(i)).collect(),
            Some(Indices::U32(v)) => v.clone(),
            None => return Err("the garment has no index buffer".to_owned()),
        };
        let (triangles, left_over) = wide.as_chunks::<3>();
        if !left_over.is_empty() {
            return Err(format!("the garment's {} indices are not whole triangles", wide.len()));
        }
        let triangles = triangles.to_vec();
        if triangles.iter().flatten().any(|&i| i as usize >= vertices) {
            return Err("the garment's indices name a vertex it does not have".to_owned());
        }
        let rest_normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(v)) => Some(v.clone()),
            _ => None,
        };
        let rest_tangents = match mesh.attribute(Mesh::ATTRIBUTE_TANGENT) {
            Some(VertexAttributeValues::Float32x4(v)) => Some(v.clone()),
            _ => None,
        };
        let mut rest_sums = vec![Vec3::ZERO; vertices];
        face_sums(&rest_positions, &triangles, &mut rest_sums);
        Ok(Self {
            handle,
            rest_positions,
            joints,
            weights,
            triangles,
            rest_normals,
            rest_sums,
            rest_tangents,
            world: vec![[0.0; 3]; vertices],
            local: vec![[0.0; 3]; vertices],
            sums: vec![Vec3::ZERO; vertices],
        })
    }

    /// Takes the skin off a copy of the mesh: the CPU skins what the cloth does not place, so the pipeline must
    /// not expect joints.
    pub fn strip_skin(mesh: &mut Mesh) {
        mesh.remove_attribute(Mesh::ATTRIBUTE_JOINT_INDEX);
        mesh.remove_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT);
    }

    /// Writes the mesh for the cloth `layer` as it is now. `mats` are the garment skin's skinning matrices and
    /// `local_from_world` takes the world to the mesh entity's space.
    pub fn write(
        &mut self,
        mesh: &mut Mesh,
        layer: &Layer,
        mats: &[Skinning],
        local_from_world: Mat4,
    ) -> Result<(), String> {
        let binding = &layer.cloth.binding;
        let x = &layer.state.x;
        for v in 0..self.world.len() {
            self.world[v] = if binding.particle[v] != NONE {
                x[binding.particle[v] as usize]
            } else if binding.triangle[v] != NONE {
                let [a, b, c] = layer.cloth.triangles[binding.triangle[v] as usize]
                    .map(|i| Vec3::from_array(x[i as usize]));
                let n = (b - a).cross(c - a);
                let length = n.length();
                if length <= 0.0 {
                    return Err(format!(
                        "the proxy triangle {} of vertex {v} has collapsed to zero area",
                        binding.triangle[v]
                    ));
                }
                let w = binding.barycentric[v];
                let point = a * w[0] + b * w[1] + c * w[2];
                (point + n * (binding.offset[v] / length)).to_array()
            } else {
                skin::blend(mats, self.joints[v], self.weights[v], self.rest_positions[v], true)
            };
        }
        for (local, world) in self.local.iter_mut().zip(&self.world) {
            *local = local_from_world.transform_point3(Vec3::from_array(*world)).to_array();
        }
        let Some(VertexAttributeValues::Float32x3(positions)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
        else {
            return Err("the mesh lost its POSITION attribute".to_owned());
        };
        positions.copy_from_slice(&self.local);
        if self.rest_normals.is_none() && self.rest_tangents.is_none() {
            return Ok(());
        }
        face_sums(&self.local, &self.triangles, &mut self.sums);
        let turn = |v: usize| {
            let (rest, now) = (self.rest_sums[v], self.sums[v]);
            if rest.length_squared() > 0.0 && now.length_squared() > 0.0 {
                Quat::from_rotation_arc(rest.normalize(), now.normalize())
            } else {
                Quat::IDENTITY
            }
        };
        if let (Some(rest), Some(VertexAttributeValues::Float32x3(normals))) =
            (&self.rest_normals, mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL))
        {
            for (v, out) in normals.iter_mut().enumerate() {
                *out = (turn(v) * Vec3::from_array(rest[v])).to_array();
            }
        }
        if let (Some(rest), Some(VertexAttributeValues::Float32x4(tangents))) =
            (&self.rest_tangents, mesh.attribute_mut(Mesh::ATTRIBUTE_TANGENT))
        {
            for (v, out) in tangents.iter_mut().enumerate() {
                let t = turn(v) * Vec3::new(rest[v][0], rest[v][1], rest[v][2]);
                *out = [t.x, t.y, t.z, rest[v][3]];
            }
        }
        Ok(())
    }
}
