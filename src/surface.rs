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
//! 5. the row's normal `b` is the weighted mean of the candidates' normals, normalised;
//! 6. each candidate is a wall, its plane at the standoff (point `p_i`, normal `n_i`); its offset along `b` is where the
//!    line from the particle `x` along `-b` meets that plane, `d_i = b.x - n_i.(x - p_i) / c_i` with
//!    `c_i = max(n_i.b, GROOVE_COSINE_MIN)`; the mean is `m = sum w_i d_i / sum w_i` and the row's offset
//!    `d = m + max(0, max_i w_i (d_i - m))`, the candidates in ascending triangle index ([`blend_plane`]);
//! 7. the row's plane has the normal `b` and the point `q + (d - b.q) b`, `q` the weighted mean of the candidates'
//!    points: the mean point moved along the normal onto the offset;
//! 8. the start plane is the same candidates at the same weights on the surface posed at the frame's start, for the
//!    same particle position.
//!
//! The offset is `Ladvien/golem_mcp` issue 321's (spec 4.1). The plane until 4.0 was the mean point itself, which in a
//! groove of walls `psi` apart stands `(h - s) sin^2(psi/2)` farther off each wall than the standoff `s` for a particle
//! `h` off them (22.8 mm on regular_male's cape in its armpit, 27.8 on nora's, for `s` = 10 mm). The issue's
//! construction is `d = max_i d_i`: the plane's point nearest the particle stands `s` off every wall. This deviates
//! from that literal maximum on purpose: a candidate raises the plane above the mean by its weight times its excess,
//! so at full weight it is the issue's maximum and at weight 0 it adds nothing. The literal maximum ignores the
//! weights, so a triangle entering the band at weight 0 could make the plane jump; a bound relaxed by
//! `pickBand (1 - w) / w` is continuous on paper but moved the plane 104.6 mm for a 10 micrometre step of a particle
//! between two plates 0.2 m apart, against 6.8 mm for this form and 3.4 mm for the mean point. A wall more than 75
//! degrees from `b` is taken at 75 degrees, so every `d_i` is finite; where such walls hold the plane above the particle
//! higher than the walls within 75 degrees alone would, the row is refused ([`SurfaceError::GrooveTooNarrow`]).
//!
//! The plane is a continuous function of the particle's position, so a held pose cannot settle into a cycle between two
//! triangles that are nearly as far (the rule that took one nearest triangle did, at 0.01 to 0.15 mm a frame).
//!
//! There is no search radius. The nearest distance, and then every triangle in the band, is found exactly by a bounding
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
/// The cosine between a wall's normal and the row's normal below which the wall is taken at this cosine, so that its
/// offset stays finite, and below which walls that set a plane pushing the particle are refused
/// ([`SurfaceError::GrooveTooNarrow`]). From `Ladvien/golem_mcp` issue 321: in a V-groove both walls are `psi / 2` from
/// the row's normal, and `psi` over 150 degrees is a slot too narrow for one plane. cos(75 degrees), written out as
/// the reference's `GROOVE_COSINE_MIN` is, so the two are the same bits.
pub const GROOVE_COSINE_MIN: f64 = 0.258_819_045_102_520_74;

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
    /// The row's plane would push its particle, held there by walls more than 75 degrees from its normal higher than
    /// the walls within 75 degrees alone would hold it: a slot too narrow for one plane to stand off every side
    /// ([`GROOVE_COSINE_MIN`]).
    GrooveTooNarrow {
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
            Self::GrooveTooNarrow { triangle } => {
                write!(
                    f,
                    "skin surface triangle {triangle}'s row is in a slot too narrow for one plane: walls more than 75 \
                     degrees from its normal would push the particle"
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
/// put in `out` (cleared first). Exact: the nearest distance and every triangle in the band are found over the whole
/// hierarchy. Returns the nearest triangle with the lowest index (the next frame's `hint`: it only makes the search
/// faster, never changes the answer), or `None` for a surface of no triangles below `limit`.
///
/// One walk finds both. The nearer child is visited first, and a box is skipped only when no triangle in it can be
/// within `width` of the nearest found so far, which is never nearer than the nearest of all: so every triangle of
/// the band is met. Each triangle met that close is kept with its distance, and those outside the band of the final
/// nearest are dropped at the end. (Two walks, one for the nearest and one for the band, meet the same triangles
/// twice: on the 4.0 fixtures, 18 to 52 triangles and 32 to 75 boxes a row each time, half of the stack's frame.)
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
    if bvh.nodes.is_empty() || bvh.nodes[0].lowest >= limit {
        return None;
    }
    let corners = |t: u32| topology.triangles[t as usize].map(|v| posed.vertices[v as usize]);
    let mut nearest: Option<T> = None;
    if let Some(t) = hint.filter(|&t| t < limit) {
        let [a, b, c] = corners(t);
        nearest = Some(distance_to(p, a, b, c).0);
    }
    // Each entry is a node and its box's distance from `p`, which is kept so that it is computed once.
    // The stack holds at most one more entry than the hierarchy is deep, and a hierarchy that halves its
    // triangles at every split is at most 33 deep for the 2^32 triangles a `u32` can name.
    let mut stack = [(0_u32, T::ZERO); MAX_DEPTH];
    stack[0] = (0, box_gap(&posed.boxes[0], p));
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let (index, gap) = stack[top];
        if let Some(best) = nearest
            && gap >= best + width
        {
            continue;
        }
        let node = bvh.nodes[index as usize];
        if node.count > 0 {
            for &t in &bvh.order[node.first as usize..(node.first + node.count) as usize] {
                if t < limit {
                    let [a, b, c] = corners(t);
                    let (d, v, w) = distance_to(p, a, b, c);
                    if nearest.is_none_or(|best| d < best) {
                        nearest = Some(d);
                    }
                    if nearest.is_some_and(|best| d < best + width) {
                        // `weight` holds the distance until the nearest is known.
                        out.push(Candidate { triangle: t, v, w, weight: d });
                    }
                }
            }
        } else {
            let (l, r) = (node.left, node.right);
            let lk = box_gap(&posed.boxes[l as usize], p);
            let rk = box_gap(&posed.boxes[r as usize], p);
            // The nearer child is popped first, so the nearest found falls fast.
            let (near, far) = if lk <= rk { ((l, lk), (r, rk)) } else { ((r, rk), (l, lk)) };
            for child in [far, near] {
                if bvh.nodes[child.0 as usize].lowest < limit {
                    stack[top] = child;
                    top += 1;
                }
            }
        }
    }
    let nearest = nearest?;
    let edge = nearest + width;
    out.retain_mut(|c| {
        let d = c.weight;
        c.weight = band_weight(d, nearest, width);
        d < edge && c.weight > T::ZERO
    });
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

/// The unit vertex normals ([`vertex_normal`]) of one pose of the surface over its first `limit` triangles, each
/// computed the first time a plane asks for it and kept until the pose is written again ([`Normals::clear`]).
///
/// A row's candidates share corners with each other and with the rows next to it, so a frame asks for the same vertex
/// many times: on the 4.0 fixtures 22 to 45 asks a row (3.6 to 7.6 candidates, 3 corners each, on 2 poses), each
/// summing the 6 or so triangles round the vertex. A kept normal is the value [`vertex_normal`] gives, so a plane is
/// the same bits either way; a vertex with no normal is not kept, and is refused again the next time it is asked for.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Normals<T> {
    limit: u32,
    /// The generation of the pose: a vertex whose `stamp` is this has its normal in `normal`.
    now: u32,
    stamp: Vec<u32>,
    normal: Vec<[T; 3]>,
}

impl<T: Real> Normals<T> {
    /// No normal kept, for a surface of `vertices` vertices read below `limit`.
    pub(crate) fn new(vertices: usize, limit: u32) -> Self {
        Self { limit, now: 1, stamp: vec![0; vertices], normal: vec![[T::ZERO; 3]; vertices] }
    }

    /// Forgets every normal: the pose is about to be written.
    pub(crate) fn clear(&mut self) {
        self.now = self.now.wrapping_add(1);
        if self.now == 0 {
            self.stamp.fill(0);
            self.now = 1;
        }
    }

    /// The normal at `vertex` of `vertices`, the pose these normals are of.
    fn get(
        &mut self,
        topology: &Topology,
        vertices: &[[T; 3]],
        vertex: u32,
        area_min: T,
    ) -> Result<[T; 3], SurfaceError> {
        let v = vertex as usize;
        if self.stamp[v] == self.now {
            return Ok(self.normal[v]);
        }
        let normal = vertex_normal(topology, vertices, vertex, self.limit, area_min)?;
        self.stamp[v] = self.now;
        self.normal[v] = normal;
        Ok(normal)
    }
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
    plane_with(topology, vertices, face, v, w, standoff, &mut |vertex| {
        vertex_normal(topology, vertices, vertex, limit, area_min)
    })
}

/// [`plane_at`], with the corners' unit normals from `normal`.
fn plane_with<T: Real>(
    topology: &Topology,
    vertices: &[[T; 3]],
    face: u32,
    v: T,
    w: T,
    standoff: T,
    normal_at: &mut impl FnMut(u32) -> Result<[T; 3], SurfaceError>,
) -> Result<([T; 3], [T; 3]), SurfaceError> {
    let corners = topology.triangles[face as usize];
    let [a, b, c] = corners.map(|i| vertices[i as usize]);
    let n0 = normal_at(corners[0])?;
    let n1 = normal_at(corners[1])?;
    let n2 = normal_at(corners[2])?;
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

/// One candidate of a row as a wall while its plane is made: its plane's point and normal, then its offset along the
/// row's normal and whether it is within 75 degrees of it ([`GROOVE_COSINE_MIN`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Wall<T> {
    at: [T; 3],
    normal: [T; 3],
    offset: T,
    wide: bool,
}

/// The row's plane on `vertices` for the particle at `p` (steps 5 to 7 of the module's list): the normal is the
/// weighted mean of the candidates' normals, normalised, and the point the weighted mean of their points moved along
/// it onto the groove offset. `candidates` is not empty.
#[allow(clippy::too_many_arguments)]
pub fn blend_plane<T: Real>(
    topology: &Topology,
    vertices: &[[T; 3]],
    candidates: &[Candidate<T>],
    limit: u32,
    standoff: T,
    p: [T; 3],
    area_min: T,
) -> Result<([T; 3], [T; 3]), SurfaceError> {
    let mut walls = Vec::with_capacity(candidates.len());
    blend_with(topology, vertices, candidates, standoff, p, &mut walls, &mut |vertex| {
        vertex_normal(topology, vertices, vertex, limit, area_min)
    })
}

/// [`blend_plane`], with the vertex normals kept in `normals`, which are of `vertices` below their limit, and `walls`
/// the caller's room for the candidates' walls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blend_plane_kept<T: Real>(
    topology: &Topology,
    vertices: &[[T; 3]],
    normals: &mut Normals<T>,
    candidates: &[Candidate<T>],
    standoff: T,
    p: [T; 3],
    walls: &mut Vec<Wall<T>>,
    area_min: T,
) -> Result<([T; 3], [T; 3]), SurfaceError> {
    blend_with(topology, vertices, candidates, standoff, p, walls, &mut |vertex| {
        normals.get(topology, vertices, vertex, area_min)
    })
}

/// [`blend_plane`], with the corners' unit normals from `normal`, the walls written to `walls` (cleared first).
fn blend_with<T: Real>(
    topology: &Topology,
    vertices: &[[T; 3]],
    candidates: &[Candidate<T>],
    standoff: T,
    p: [T; 3],
    walls: &mut Vec<Wall<T>>,
    normal_at: &mut impl FnMut(u32) -> Result<[T; 3], SurfaceError>,
) -> Result<([T; 3], [T; 3]), SurfaceError> {
    let first = candidates.first().map_or(0, |c| c.triangle);
    walls.clear();
    let mut point = [T::ZERO; 3];
    let mut direction = [T::ZERO; 3];
    let mut total = T::ZERO;
    for c in candidates {
        let (at, normal) = plane_with(topology, vertices, c.triangle, c.v, c.w, standoff, normal_at)?;
        for k in 0..3 {
            point[k] = point[k] + c.weight * at[k];
            direction[k] = direction[k] + c.weight * normal[k];
        }
        total = total + c.weight;
        walls.push(Wall { at, normal, offset: T::ZERO, wide: false });
    }
    for k in 0..3 {
        point[k] = point[k] / total;
        direction[k] = direction[k] / total;
    }
    let length = dot(direction, direction).sqrt();
    if !length.is_finite() || length < T::from_f64(SMOOTH_NORMAL_MIN) {
        return Err(SurfaceError::NoBlendedNormal { triangle: first });
    }
    let normal = [direction[0] / length, direction[1] / length, direction[2] / length];
    // Each wall's offset along the row's normal: where the line from the particle along `-normal` meets the wall's
    // plane, the wall's cosine clamped at `GROOVE_COSINE_MIN` so that it is finite.
    let height = dot(normal, p);
    let least = T::from_f64(GROOVE_COSINE_MIN);
    let mut weighted = T::ZERO;
    let mut weighted_wide = T::ZERO;
    let mut total_wide = T::ZERO;
    for (c, wall) in candidates.iter().zip(walls.iter_mut()) {
        let cosine = dot(wall.normal, normal);
        wall.wide = cosine >= least;
        let clamped = if cosine < least { least } else { cosine };
        wall.offset = height - dot(wall.normal, sub(p, wall.at)) / clamped;
        weighted = weighted + c.weight * wall.offset;
        if wall.wide {
            weighted_wide = weighted_wide + c.weight * wall.offset;
            total_wide = total_wide + c.weight;
        }
    }
    // The offset `m + max(0, max_i w_i (d_i - m))`, of every wall and of the wide walls alone.
    let mean = weighted / total;
    let mean_wide = weighted_wide / total_wide;
    let mut excess = T::ZERO;
    let mut excess_wide = T::ZERO;
    for (c, wall) in candidates.iter().zip(walls.iter()) {
        let rise = c.weight * (wall.offset - mean);
        if rise > excess {
            excess = rise;
        }
        if wall.wide {
            let rise = c.weight * (wall.offset - mean_wide);
            if rise > excess_wide {
                excess_wide = rise;
            }
        }
    }
    let offset = mean + excess;
    // The plane pushes the particle, and the narrow walls hold it there higher than the wide walls alone would.
    if offset > height && (total_wide <= T::ZERO || offset > mean_wide + excess_wide) {
        return Err(SurfaceError::GrooveTooNarrow { triangle: first });
    }
    let shift = offset - dot(normal, point);
    Ok(([point[0] + shift * normal[0], point[1] + shift * normal[1], point[2] + shift * normal[2]], normal))
}
