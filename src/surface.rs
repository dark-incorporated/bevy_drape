//! The skin a backstop row reads: the triangles of the posed surface nearest the particle, blended into one plane every
//! solver frame.
//!
//! This is `golem_blender.dressing.xpbd.surface` in a generic float type: the same operations in the same order,
//! so in `f64` the crate gives the reference's bits and in `f32` the same planes within rounding.
//! For each skin row and frame the stack makes both planes the step interpolates (`ClothStack::step`):
//!
//! 1. the surface is posed at the frame's end;
//! 2. the row's candidates, among the first `surfaceTriangles` of the surface (the layers beneath its cloth), are the
//!    triangles whose exact distance to the particle's position at the frame's start (Ericson, *Real-Time Collision
//!    Detection*, 5.1.5) is less than the nearest one's plus the file's `pickBand`;
//! 3. a candidate's weight is the smoothstep of `1 - (distance - nearest) / pickBand`: 1 at the nearest, 0 at the band's
//!    far edge ([`band_weight`]);
//! 4. a candidate's plane has its normal the barycentric blend, at the closest point, of the corners' unit vertex normals
//!    (each the normalised sum of the area-weighted normals of the triangles around the vertex, in ascending index),
//!    normalised (Phong, DOI 10.1145/360825.360839), and its point that point of the triangle moved `standoff` out
//!    along the normal ([`plane_at`]);
//! 5. the row's plane is the weighted mean of the candidates' points and of their normals, the candidates in
//!    ascending triangle index, the normal then normalised ([`blend_plane`]);
//! 6. the start plane is the same candidates at the same weights on the surface posed at the frame's start.
//!
//! The plane is a continuous function of the particle's position, so a held pose cannot settle into a cycle between two
//! triangles that are nearly as far (the rule that took one nearest triangle did, at 0.01 to 0.15 mm a frame).
//!
//! A row whose particle sits between two parts of the skin that face each other, as the belly and the raised thigh do
//! in a sit, is pinched ([`pinch`]): no one plane keeps it out of both, and the plane picked each frame flips between
//! them, so the step does not push it but carries it with the two surfaces (Baraff, Witkin & Kass 2003, "Untangling
//! cloth", DOI 10.1145/882262.882357, section 4.2, collision flypapering).
//!
//! There is no search radius for the plane. The nearest distance, and then every triangle in the band, is found exactly by a bounding
//! volume hierarchy built once over the rest surface and refitted to every pose: a box is skipped only when no triangle
//! in it can be nearer than the best found (or, for the band, inside the band). A triangle of exactly no area in a
//! pose is refused by name, as is a vertex with no normal.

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

/// How far from the particle, in metres, a triangle may be and still pinch it ([`pinch`]): twice the standoff a
/// garment keeps from the skin (golem's `BACKSTOP_STANDOFF_M`, 10 mm), so a particle held at its standoff from one
/// surface is pinched once the other comes within its own standoff of the cloth. Baraff, Witkin & Kass 2003 (DOI
/// 10.1145/882262.882357), section 4.4: a particle is pinched when it is "in close proximity to multiple distinct
/// surfaces".
pub const PINCH_REACH_M: f64 = 0.02;
/// Two triangles are distinct surfaces when their unit normals are at least 45 degrees apart: the cosine of the angle
/// between them is at most this. Baraff, Witkin & Kass 2003, section 4.4: one surface folded back on itself pinches
/// when its parts have "reasonably opposing" normals. Measured on the sit of golem issue 328 (hip and knee 60 and 90
/// degrees, skirt and dress, three bodies): at 90 degrees the crease between the side of the hip and the top of the
/// thigh, about 60 degrees, was not pinched and its plane flipped 40 to 67 degrees a frame (10 mm a frame); at 30
/// degrees one skirt still moved 0.42 mm a frame; at 45 degrees all twelve came to rest.
pub const PINCH_OPPOSE_COS: f64 = core::f64::consts::FRAC_1_SQRT_2;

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
    /// The planes of the triangles in a row's band face so nearly opposite ways that their weighted mean has no
    /// direction.
    NoBlendedNormal {
        /// The lowest-indexed triangle of the band.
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
            Self::NoBlendedNormal { triangle } => {
                write!(
                    f,
                    "skin surface triangle {triangle} has no blended normal: its candidates' normals oppose"
                )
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

/// The distance from `p` to the triangle, with the weights of the nearest point.
#[inline]
fn distance_to<T: Real>(p: [T; 3], a: [T; 3], b: [T; 3], c: [T; 3]) -> (T, T, T) {
    let (v, w) = closest_weights(p, a, b, c);
    let d = sub(p, point_at(a, b, c, v, w));
    (dot(d, d).sqrt(), v, w)
}

/// The distance from `p` to the box `bounds`: no triangle in it is nearer.
#[inline]
fn box_gap<T: Real>(bounds: &[T; 6], p: [T; 3]) -> T {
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
    squared.sqrt()
}

/// The weight of a triangle `distance` away when the nearest is `nearest` away: 1 at the nearest, 0 at `band` further,
/// the smoothstep between (the reference's `band_weight`).
#[inline]
pub fn band_weight<T: Real>(distance: T, nearest: T, band: T) -> T {
    let mut t = T::ONE - (distance - nearest) / band;
    if t < T::ZERO {
        t = T::ZERO;
    }
    if t > T::ONE {
        t = T::ONE;
    }
    (t * t) * (T::from_f64(3.0) - T::from_f64(2.0) * t)
}

/// A triangle in a row's band: its nearest point to the particle is at the weights `(v, w)`, and `weight` is its band
/// weight (more than 0, at most 1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate<T> {
    /// The triangle.
    pub triangle: u32,
    /// The weights of the nearest point: `a + (b - a) v + (c - a) w`.
    pub v: T,
    /// See `v`.
    pub w: T,
    /// The band weight.
    pub weight: T,
}

/// The candidates of the row at `p`: every triangle of the first `limit` of `posed` less than `band` further from `p`
/// than the nearest one, in ascending triangle index, each with the weights of its nearest point and its band weight,
/// put in `out` (cleared first). Exact: the nearest distance is found over the whole hierarchy, then every triangle in
/// the band. Returns the nearest triangle with the lowest index (the next frame's `hint`: it only makes the search
/// faster, never changes the answer), or `None` for a surface of no triangles below `limit`.
#[allow(clippy::too_many_arguments)]
pub fn band<T: Real>(
    topology: &Topology,
    bvh: &Bvh,
    posed: &Posed<T>,
    p: [T; 3],
    width: T,
    limit: u32,
    hint: Option<u32>,
    out: &mut Vec<Candidate<T>>,
) -> Option<u32> {
    out.clear();
    if bvh.nodes.is_empty() {
        return None;
    }
    let corners = |t: u32| topology.triangles[t as usize].map(|v| posed.vertices[v as usize]);
    // The nearest distance.
    let mut nearest: Option<T> = None;
    if let Some(t) = hint.filter(|&t| t < limit) {
        let [a, b, c] = corners(t);
        nearest = Some(distance_to(p, a, b, c).0);
    }
    let mut stack = [0_u32; MAX_DEPTH];
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let node = bvh.nodes[stack[top] as usize];
        if node.lowest >= limit {
            continue;
        }
        if let Some(best) = nearest
            && box_gap(&posed.boxes[stack[top] as usize], p) > best
        {
            continue;
        }
        if node.count > 0 {
            for &t in &bvh.order[node.first as usize..(node.first + node.count) as usize] {
                if t < limit {
                    let [a, b, c] = corners(t);
                    let (d, _, _) = distance_to(p, a, b, c);
                    if nearest.is_none_or(|best| d < best) {
                        nearest = Some(d);
                    }
                }
            }
        } else {
            let (l, r) = (node.left, node.right);
            let lk = box_gap(&posed.boxes[l as usize], p);
            let rk = box_gap(&posed.boxes[r as usize], p);
            // The nearer child is popped first.
            let (near, far) = if lk <= rk { (l, r) } else { (r, l) };
            // The stack holds at most one more entry than the hierarchy is deep, and a hierarchy that halves its
            // triangles at every split is at most 33 deep for the 2^32 triangles a `u32` can name.
            stack[top] = far;
            stack[top + 1] = near;
            top += 2;
        }
    }
    let nearest = nearest?;
    // Every triangle in the band.
    let edge = nearest + width;
    top = 1;
    stack[0] = 0;
    while top > 0 {
        top -= 1;
        let node = bvh.nodes[stack[top] as usize];
        if node.lowest >= limit || box_gap(&posed.boxes[stack[top] as usize], p) >= edge {
            continue;
        }
        if node.count > 0 {
            for &t in &bvh.order[node.first as usize..(node.first + node.count) as usize] {
                if t < limit {
                    let [a, b, c] = corners(t);
                    let (d, v, w) = distance_to(p, a, b, c);
                    if d < edge {
                        let weight = band_weight(d, nearest, width);
                        if weight > T::ZERO {
                            out.push(Candidate { triangle: t, v, w, weight });
                        }
                    }
                }
            }
        } else {
            stack[top] = node.right;
            stack[top + 1] = node.left;
            top += 2;
        }
    }
    out.sort_unstable_by_key(|c| c.triangle);
    out.iter().find(|c| c.weight >= T::ONE).map(|c| c.triangle)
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

/// The row's plane on `vertices`: the weighted mean, in candidate order, of its candidates' planes' points and normals
/// ([`plane_at`]), the normal then normalised. `candidates` is not empty.
pub fn blend_plane<T: Real>(
    topology: &Topology,
    vertices: &[[T; 3]],
    candidates: &[Candidate<T>],
    limit: u32,
    standoff: T,
    area_min: T,
) -> Result<([T; 3], [T; 3]), SurfaceError> {
    let mut point = [T::ZERO; 3];
    let mut direction = [T::ZERO; 3];
    let mut total = T::ZERO;
    for c in candidates {
        let (at, normal) = plane_at(topology, vertices, c.triangle, limit, c.v, c.w, standoff, area_min)?;
        for k in 0..3 {
            point[k] = point[k] + c.weight * at[k];
            direction[k] = direction[k] + c.weight * normal[k];
        }
        total = total + c.weight;
    }
    for k in 0..3 {
        point[k] = point[k] / total;
        direction[k] = direction[k] / total;
    }
    let length = dot(direction, direction).sqrt();
    if !length.is_finite() || length < T::from_f64(SMOOTH_NORMAL_MIN) {
        return Err(SurfaceError::NoBlendedNormal { triangle: candidates.first().map_or(0, |c| c.triangle) });
    }
    Ok((point, [direction[0] / length, direction[1] / length, direction[2] / length]))
}

/// A triangle within [`PINCH_REACH_M`] of a particle: the weights `(v, w)` of its nearest point and the distance to it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Near<T> {
    /// The triangle.
    pub triangle: u32,
    /// The weights of the nearest point: `a + (b - a) v + (c - a) w`.
    pub v: T,
    /// See `v`.
    pub w: T,
    /// The distance from the particle to that point.
    pub distance: T,
}

/// The unit normal of the triangle `a`, `b`, `c` in that winding. The surface was refitted, so it has area.
#[inline]
fn face_normal<T: Real>(a: [T; 3], b: [T; 3], c: [T; 3]) -> [T; 3] {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let length = dot(n, n).sqrt();
    [n[0] / length, n[1] / length, n[2] / length]
}

/// Where a pinched particle goes over the window, or `None` when it is not pinched.
///
/// The particle at `p` (its position at the window's start) is pinched when, among the triangles of the first `limit`
/// of `next` (the surface at the window's end) less than [`PINCH_REACH_M`] from it, there are two that face each
/// other (Baraff, Witkin & Kass 2003, DOI 10.1145/882262.882357, section 4.4): `A`, the nearest, and `B`, the nearest
/// of the others whose unit face normal is at least 45 degrees from `A`'s (cosine at most [`PINCH_OPPOSE_COS`]) and
/// that lie in front of each other (`B`'s nearest point is on the outer side of `A`'s plane, and `A`'s of `B`'s). A
/// tie in distance goes to the lower triangle index.
///
/// The goal is BWK's eq. (2) with eq. (1)'s goal for each surface: the particle's place relative to each of the two
/// is fixed at the window's start and carried to its end, `g = (p + (q1 - q0)) + (n1 - n0) h`, where `q0`, `n0` and
/// `q1`, `n1` are the nearest point (at the same weights on the same triangle) and its smooth normal ([`plane_at`]
/// with no standoff) on `prev` and on `next`, and `h = (p - q0) . n0` is the particle's height above that surface;
/// the goal is the mean of the two, `(g_A + g_B) / 2`. Like the paper's, the rule keeps no history: it is decided
/// again every window. `near` is scratch, cleared first.
#[allow(clippy::too_many_arguments)]
pub fn pinch<T: Real>(
    topology: &Topology,
    bvh: &Bvh,
    prev: &Posed<T>,
    next: &Posed<T>,
    p: [T; 3],
    limit: u32,
    area_min: T,
    near: &mut Vec<Near<T>>,
) -> Result<Option<[T; 3]>, SurfaceError> {
    near.clear();
    if bvh.nodes.is_empty() {
        return Ok(None);
    }
    let reach = T::from_f64(PINCH_REACH_M);
    let corners = |t: u32| topology.triangles[t as usize].map(|v| next.vertices[v as usize]);
    let mut stack = [0_u32; MAX_DEPTH];
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let node = bvh.nodes[stack[top] as usize];
        if node.lowest >= limit || box_gap(&next.boxes[stack[top] as usize], p) >= reach {
            continue;
        }
        if node.count > 0 {
            for &t in &bvh.order[node.first as usize..(node.first + node.count) as usize] {
                if t < limit {
                    let [a, b, c] = corners(t);
                    let (distance, v, w) = distance_to(p, a, b, c);
                    if distance < reach {
                        near.push(Near { triangle: t, v, w, distance });
                    }
                }
            }
        } else {
            stack[top] = node.right;
            stack[top + 1] = node.left;
            top += 2;
        }
    }
    if near.len() < 2 {
        return Ok(None);
    }
    near.sort_unstable_by_key(|n| n.triangle);
    let mut first = 0;
    for (k, n) in near.iter().enumerate() {
        if n.distance < near[first].distance {
            first = k;
        }
    }
    let at = |n: &Near<T>| {
        let [a, b, c] = corners(n.triangle);
        (point_at(a, b, c, n.v, n.w), face_normal(a, b, c))
    };
    let (qa, na) = at(&near[first]);
    let oppose = T::from_f64(PINCH_OPPOSE_COS);
    let mut second: Option<usize> = None;
    for (k, n) in near.iter().enumerate() {
        if k == first || second.is_some_and(|s| near[s].distance <= n.distance) {
            continue;
        }
        let (qb, nb) = at(n);
        if dot(na, nb) <= oppose && dot(sub(qb, qa), na) > T::ZERO && dot(sub(qa, qb), nb) > T::ZERO {
            second = Some(k);
        }
    }
    let Some(second) = second else {
        return Ok(None);
    };
    let carried = |n: Near<T>| -> Result<[T; 3], SurfaceError> {
        let (q0, n0) = plane_at(topology, &prev.vertices, n.triangle, limit, n.v, n.w, T::ZERO, area_min)?;
        let (q1, n1) = plane_at(topology, &next.vertices, n.triangle, limit, n.v, n.w, T::ZERO, area_min)?;
        let h = dot(sub(p, q0), n0);
        Ok(core::array::from_fn(|k| (p[k] + (q1[k] - q0[k])) + (n1[k] - n0[k]) * h))
    };
    let ga = carried(near[first])?;
    let gb = carried(near[second])?;
    let half = T::from_f64(0.5);
    Ok(Some(core::array::from_fn(|k| (ga[k] + gb[k]) * half)))
}
