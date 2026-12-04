//! The skin a backstop row reads: the nearest triangle of the posed surface, picked every solver frame.
//!
//! This is `golem_blender.dressing.xpbd.surface` in a generic float type: the same operations in the same order,
//! so in `f64` the crate gives the reference's bits and in `f32` the same triangle and a plane within rounding.
//! For each skin row and frame the stack makes both planes the step interpolates (`ClothStack::step`):
//!
//! 1. the surface is posed at the frame's end;
//! 2. the row's triangle, among the first `surfaceTriangles` of the surface (the layers beneath its cloth), is the
//!    nearest one to the particle's position at the frame's start, by exact distance
//!    (Ericson, *Real-Time Collision Detection*, 5.1.5), the distance compared in whole multiples of the file's
//!    `pickQuantum` and a tie going to the lowest triangle index;
//! 3. the plane's normal is the barycentric blend, at the closest point, of the corners' unit vertex normals (each the
//!    normalised sum of the area-weighted normals of the triangles around the vertex, in ascending index), normalised
//!    (Phong, DOI 10.1145/360825.360839);
//! 4. its point is that point of the triangle moved `standoff` out along the normal;
//! 5. the start plane is the same triangle at the same weights on the surface posed at the frame's start.
//!
//! There is no search radius. The nearest triangle is found exactly by a bounding volume hierarchy built once over the
//! rest surface and refitted to every pose: a box is skipped only when no triangle in it can beat the best found, by
//! the same `(quantised distance, index)` order the pick uses, with a margin of one quantum for the rounding of the
//! box's distance. A triangle of exactly no area in a pose is refused by name, as is a vertex with no normal.

use crate::real::Real;
use core::fmt;

/// Triangles in a leaf of the hierarchy.
const LEAF_TRIANGLES: usize = 4;
/// The query's stack length: more than the deepest the hierarchy can go plus one (a leaf holds at most
/// [`LEAF_TRIANGLES`] of at most 2^32 triangles, and every split halves the count).
const MAX_DEPTH: usize = 40;
/// The blended vertex normal is shorter than this where the three point nearly opposite ways, which is an angle of
/// 179.9 degrees: the surface folds back on itself there and has no smooth normal. The reference's
/// `SMOOTH_NORMAL_MIN`.
pub const SMOOTH_NORMAL_MIN: f64 = 1.0e-3;

/// Why a pose of the surface gives no plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurfaceError {
    /// A triangle of the posed surface has exactly no area.
    Collapsed {
        /// The triangle.
        triangle: u32,
    },
    /// The triangles around a vertex of the picked triangle have no area between them: no vertex normal.
    NoVertexNormal {
        /// The vertex.
        vertex: u32,
    },
    /// The three vertex normals of the picked triangle oppose each other so that their blend has no direction.
    NoSmoothNormal {
        /// The picked triangle.
        triangle: u32,
    },
}

impl fmt::Display for SurfaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Collapsed { triangle } => {
                write!(f, "skin surface triangle {triangle} has collapsed to zero area in a pose")
            }
            Self::NoVertexNormal { vertex } => {
                write!(f, "skin surface vertex {vertex} has no normal: the triangles around it have no area")
            }
            Self::NoSmoothNormal { triangle } => {
                write!(f, "skin surface triangle {triangle} has no smooth normal: its vertex normals oppose")
            }
        }
    }
}

impl std::error::Error for SurfaceError {}

/// The surface's connectivity: its triangles and, for each vertex, the triangles around it in ascending index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Topology {
    triangles: Vec<[u32; 3]>,
    offsets: Vec<u32>,
    around: Vec<u32>,
}

impl Topology {
    /// The connectivity of `triangles` over `vertices` vertices (every index is below `vertices`: the reader has
    /// checked).
    pub fn new(triangles: Vec<[u32; 3]>, vertices: usize) -> Self {
        let mut counts = vec![0_u32; vertices + 1];
        for corners in &triangles {
            for &v in corners {
                counts[v as usize + 1] += 1;
            }
        }
        for v in 0..vertices {
            counts[v + 1] += counts[v];
        }
        let mut fill = counts.clone();
        let mut around = vec![0_u32; counts[vertices] as usize];
        // Triangles are visited in ascending index, so each vertex's list is ascending.
        for (t, corners) in triangles.iter().enumerate() {
            for &v in corners {
                around[fill[v as usize] as usize] = t as u32;
                fill[v as usize] += 1;
            }
        }
        Self { triangles, offsets: counts, around }
    }

    /// The triangles, three vertex indices each.
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }

    /// How many vertices the surface has.
    pub fn vertex_count(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The triangles around `vertex` below `limit`, ascending.
    fn around(&self, vertex: u32, limit: u32) -> impl Iterator<Item = u32> + '_ {
        self.around[self.offsets[vertex as usize] as usize..self.offsets[vertex as usize + 1] as usize]
            .iter()
            .copied()
            .take_while(move |&t| t < limit)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Node {
    /// Children, or 0 for a leaf (the root is node 0, never a child).
    left: u32,
    right: u32,
    /// A leaf's triangles are `order[first..first + count]`; `count` is 0 for an inner node.
    first: u32,
    count: u32,
    /// The lowest triangle index under the node.
    lowest: u32,
}

/// The shape of the hierarchy over the triangles: built once from the rest surface, never changed. The boxes that fit
/// a pose are in [`Posed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bvh {
    nodes: Vec<Node>,
    order: Vec<u32>,
}

impl Bvh {
    /// Splits the triangles at the median of their centres along the longest side of the centres' box, until a node
    /// holds `LEAF_TRIANGLES` or fewer. Deterministic: ties in the sort go by triangle index.
    pub fn build(topology: &Topology, rest: &[[f32; 3]]) -> Self {
        let centres: Vec<[f32; 3]> = topology
            .triangles
            .iter()
            .map(|c| {
                core::array::from_fn(|k| {
                    ((rest[c[0] as usize][k] + rest[c[1] as usize][k]) + rest[c[2] as usize][k]) / 3.0
                })
            })
            .collect();
        let mut order: Vec<u32> = (0..topology.triangles.len() as u32).collect();
        let mut nodes = Vec::new();
        if !order.is_empty() {
            Self::split(&mut nodes, &mut order, 0, topology.triangles.len(), &centres);
        }
        Self { nodes, order }
    }

    /// Builds the node over `order[from..to]` and its subtree; returns the node's index.
    fn split(nodes: &mut Vec<Node>, order: &mut [u32], from: usize, to: usize, centres: &[[f32; 3]]) -> u32 {
        let me = nodes.len() as u32;
        let lowest = order[from..to].iter().copied().min().unwrap_or(0);
        nodes.push(Node { left: 0, right: 0, first: from as u32, count: (to - from) as u32, lowest });
        if to - from <= LEAF_TRIANGLES {
            return me;
        }
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        for &t in &order[from..to] {
            for k in 0..3 {
                low[k] = low[k].min(centres[t as usize][k]);
                high[k] = high[k].max(centres[t as usize][k]);
            }
        }
        let axis = (0..3).fold(0, |best, k| if high[k] - low[k] > high[best] - low[best] { k } else { best });
        order[from..to].sort_unstable_by(|&a, &b| {
            centres[a as usize][axis].total_cmp(&centres[b as usize][axis]).then(a.cmp(&b))
        });
        let middle = from + (to - from) / 2;
        let left = Self::split(nodes, order, from, middle, centres);
        let right = Self::split(nodes, order, middle, to, centres);
        let node = &mut nodes[me as usize];
        node.left = left;
        node.right = right;
        node.count = 0;
        me
    }
}

/// The surface posed: its vertices and the boxes of the hierarchy that fit them.
#[derive(Debug, Clone, PartialEq)]
pub struct Posed<T> {
    /// The posed vertices.
    pub vertices: Vec<[T; 3]>,
    /// For each node `[min x, min y, min z, max x, max y, max z]`.
    boxes: Vec<[T; 6]>,
}

impl<T: Real> Posed<T> {
    /// A surface of `vertices` vertices, all at the origin, with the boxes of `bvh`.
    pub fn new(vertices: usize, bvh: &Bvh) -> Self {
        Self { vertices: vec![[T::ZERO; 3]; vertices], boxes: vec![[T::ZERO; 6]; bvh.nodes.len()] }
    }

    /// Fits the boxes to the vertices, checking every triangle on the way. A triangle of exactly no area is refused:
    /// the reference checks the same, so the two refuse the same poses.
    pub fn refit(&mut self, topology: &Topology, bvh: &Bvh) -> Result<(), SurfaceError> {
        // Children come after their parents in `nodes`, so going backwards visits them first.
        for n in (0..bvh.nodes.len()).rev() {
            let node = bvh.nodes[n];
            let mut low = [T::ZERO; 3];
            let mut high = [T::ZERO; 3];
            if node.count > 0 {
                let mut first = true;
                for &t in &bvh.order[node.first as usize..(node.first + node.count) as usize] {
                    let [a, b, c] = topology.triangles[t as usize].map(|v| self.vertices[v as usize]);
                    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                    let cross = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ];
                    let area2 = dot(cross, cross);
                    if !area2.is_finite() || area2 <= T::ZERO {
                        return Err(SurfaceError::Collapsed { triangle: t });
                    }
                    for p in [a, b, c] {
                        for k in 0..3 {
                            if first || p[k] < low[k] {
                                low[k] = p[k];
                            }
                            if first || p[k] > high[k] {
                                high[k] = p[k];
                            }
                        }
                        first = false;
                    }
                }
            } else {
                let (l, r) = (self.boxes[node.left as usize], self.boxes[node.right as usize]);
                for k in 0..3 {
                    low[k] = if r[k] < l[k] { r[k] } else { l[k] };
                    high[k] = if r[k + 3] > l[k + 3] { r[k + 3] } else { l[k + 3] };
                }
            }
            self.boxes[n] = [low[0], low[1], low[2], high[0], high[1], high[2]];
        }
        Ok(())
    }
}

#[inline]
fn dot<T: Real>(a: [T; 3], b: [T; 3]) -> T {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn sub<T: Real>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The weights `(v, w)` of the point of triangle `abc` nearest `p`: the point is `a + (b - a) v + (c - a) w`.
///
/// Ericson 5.1.5; the regions are tried in the book's order and the first that holds decides, as in the reference's
/// `closest_weights`. The triangle must have area (the posed surface was refitted).
#[inline]
pub fn closest_weights<T: Real>(p: [T; 3], a: [T; 3], b: [T; 3], c: [T; 3]) -> (T, T) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= T::ZERO && d2 <= T::ZERO {
        return (T::ZERO, T::ZERO);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= T::ZERO && d4 <= d3 {
        return (T::ONE, T::ZERO);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= T::ZERO && d1 >= T::ZERO && d3 <= T::ZERO {
        return (d1 / (d1 - d3), T::ZERO);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= T::ZERO && d5 <= d6 {
        return (T::ZERO, T::ONE);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= T::ZERO && d2 >= T::ZERO && d6 <= T::ZERO {
        return (T::ZERO, d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= T::ZERO && (d4 - d3) >= T::ZERO && (d5 - d6) >= T::ZERO {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (T::ONE - w, w);
    }
    let inside = T::ONE / ((va + vb) + vc);
    (vb * inside, vc * inside)
}

/// `a + (b - a) v + (c - a) w`, summed left to right.
#[inline]
fn point_at<T: Real>(a: [T; 3], b: [T; 3], c: [T; 3], v: T, w: T) -> [T; 3] {
    core::array::from_fn(|k| (a[k] + (b[k] - a[k]) * v) + (c[k] - a[k]) * w)
}

/// The distance from `p` to the triangle as a whole number of `quantum`s, with the weights of the nearest point.
#[inline]
fn distance_key<T: Real>(p: [T; 3], a: [T; 3], b: [T; 3], c: [T; 3], quantum: T) -> (f64, T, T) {
    let (v, w) = closest_weights(p, a, b, c);
    let d = sub(p, point_at(a, b, c, v, w));
    let length = dot(d, d).sqrt();
    ((length / quantum + T::from_f64(0.5)).to_f64().floor(), v, w)
}

/// The lowest key any triangle in `bounds` could have for `p`: the distance to the box less one quantum (which covers
/// the rounding of the two distances), as whole quanta.
#[inline]
fn box_key<T: Real>(bounds: &[T; 6], p: [T; 3], quantum: T) -> f64 {
    let mut squared = T::ZERO;
    for k in 0..3 {
        let below = bounds[k] - p[k];
        let above = p[k] - bounds[k + 3];
        let gap = if below > T::ZERO {
            below
        } else if above > T::ZERO {
            above
        } else {
            T::ZERO
        };
        squared = squared + gap * gap;
    }
    let length = squared.sqrt();
    let reach = if length > quantum { length - quantum } else { T::ZERO };
    (reach / quantum + T::from_f64(0.5)).to_f64().floor()
}

/// The triangle of the first `limit` of `posed` nearest `p`, and the weights of the nearest point in it. Exact: the
/// triangle with the lowest `(distance in quanta, index)`. `hint` is a triangle to try first (last frame's pick): it
/// only makes the search faster, never changes the answer.
pub fn nearest<T: Real>(
    topology: &Topology,
    bvh: &Bvh,
    posed: &Posed<T>,
    p: [T; 3],
    quantum: T,
    limit: u32,
    hint: Option<u32>,
) -> Option<(u32, T, T)> {
    struct Best<T> {
        key: f64,
        triangle: u32,
        v: T,
        w: T,
    }
    let mut best: Option<Best<T>> = None;
    let consider = |t: u32, best: &mut Option<Best<T>>| {
        let [a, b, c] = topology.triangles[t as usize].map(|v| posed.vertices[v as usize]);
        let (key, v, w) = distance_key(p, a, b, c, quantum);
        if best.as_ref().is_none_or(|b| key < b.key || (key == b.key && t < b.triangle)) {
            *best = Some(Best { key, triangle: t, v, w });
        }
    };
    if let Some(t) = hint.filter(|&t| t < limit) {
        consider(t, &mut best);
    }
    if bvh.nodes.is_empty() {
        return None;
    }
    let mut stack = [0_u32; MAX_DEPTH];
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let node = bvh.nodes[stack[top] as usize];
        let key = box_key(&posed.boxes[stack[top] as usize], p, quantum);
        if node.lowest >= limit {
            continue;
        }
        if let Some(b) = &best
            && (key > b.key || (key == b.key && node.lowest > b.triangle))
        {
            continue;
        }
        if node.count > 0 {
            for &t in &bvh.order[node.first as usize..(node.first + node.count) as usize] {
                if t < limit {
                    consider(t, &mut best);
                }
            }
        } else {
            let (l, r) = (node.left, node.right);
            let lk = box_key(&posed.boxes[l as usize], p, quantum);
            let rk = box_key(&posed.boxes[r as usize], p, quantum);
            // The nearer child is popped first.
            let (near, far) = if lk <= rk { (l, r) } else { (r, l) };
            // The stack holds at most one more entry than the hierarchy is deep, and a hierarchy that halves its
            // triangles at every split is at most 33 deep for the 2^32 triangles a `u32` can name.
            stack[top] = far;
            stack[top + 1] = near;
            top += 2;
        }
    }
    best.map(|b| (b.triangle, b.v, b.w))
}

/// The unit normal at `vertex` of `vertices`: the sum, over the triangles around it in ascending index, of
/// `(b - a) x (c - a)`, normalised. `area_min` is the shortest sum that has a direction.
fn vertex_normal<T: Real>(
    topology: &Topology,
    vertices: &[[T; 3]],
    vertex: u32,
    limit: u32,
    area_min: T,
) -> Result<[T; 3], SurfaceError> {
    let mut total = [T::ZERO; 3];
    for t in topology.around(vertex, limit) {
        let [a, b, c] = topology.triangles[t as usize].map(|v| vertices[v as usize]);
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let cross =
            [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        for k in 0..3 {
            total[k] = total[k] + cross[k];
        }
    }
    let length = dot(total, total).sqrt();
    if !length.is_finite() || length < area_min {
        return Err(SurfaceError::NoVertexNormal { vertex });
    }
    Ok([total[0] / length, total[1] / length, total[2] / length])
}

/// The plane of triangle `face` of the first `limit` of `vertices`' triangles at the weights `(v, w)`: the point of the
/// triangle moved `standoff` out along the blended unit normal, and that normal.
#[allow(clippy::too_many_arguments)]
pub fn plane_at<T: Real>(
    topology: &Topology,
    vertices: &[[T; 3]],
    face: u32,
    limit: u32,
    v: T,
    w: T,
    standoff: T,
    area_min: T,
) -> Result<([T; 3], [T; 3]), SurfaceError> {
    let corners = topology.triangles[face as usize];
    let [a, b, c] = corners.map(|i| vertices[i as usize]);
    let n0 = vertex_normal(topology, vertices, corners[0], limit, area_min)?;
    let n1 = vertex_normal(topology, vertices, corners[1], limit, area_min)?;
    let n2 = vertex_normal(topology, vertices, corners[2], limit, area_min)?;
    let u = (T::ONE - v) - w;
    let blend: [T; 3] = core::array::from_fn(|k| (u * n0[k] + v * n1[k]) + w * n2[k]);
    let length = dot(blend, blend).sqrt();
    if !length.is_finite() || length < T::from_f64(SMOOTH_NORMAL_MIN) {
        return Err(SurfaceError::NoSmoothNormal { triangle: face });
    }
    let normal = [blend[0] / length, blend[1] / length, blend[2] / length];
    let point: [T; 3] = core::array::from_fn(|k| ((u * a[k] + v * b[k]) + w * c[k]) + standoff * normal[k]);
    Ok((point, normal))
}
