#!/usr/bin/env python3
"""Runs golem's reference cloth solver over the motion of `examples/dump.rs` and compares the two.

    cd <golem_mcp checkout at the commit the fixture was made from>
    PYTHONPATH=src:blender/src:blender/_evaluate/dressing .venv/bin/python reference_compare.py GLB BEVY_DUMP.json [OUT.json]

GLB is the dressed file `dump.rs` ran on, with its body mesh (the committed fixtures have none; tests/fixtures/README.md
says how to write the one with a body). The reference is `golem_blender.dressing.xpbd` in float64, given the very arrays
the file holds (read back by `golem_mcp.cloth_export.read_cloths`, so a port bug in the Rust reader cannot hide in
both), the same skinning matrices (joint world matrix times inverse bind matrix, from the file's node tree, float64), the
same frames (fixed 1/60 s, eight substeps) and the same pins. It prints:

  1. the particle deviation, reference against `bevy_drape`, per frame of the animation and at its end; and
  2. how far the skirt (and the cape) is inside the body mesh at the end, in each: particles, the garment's render
     vertices (placed from the particles as the plugin places them), and the control, the authored garment skinned
     with no cloth.

Tolerance, stated before the first run: the two solvers are one algorithm in two precisions, so the particles agree to
`F32_TOL` file units at every frame (the f32 goldens agree to 5e-4 m in the first ten frames and 1e-4 m late; a file
unit is a metre of the file's 1.0 m figure). A deviation above it is a port bug; below it the penetration the two
report is the cloth model's, not the port's.
"""

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
from golem_blender.dressing.xpbd.rig import ClothRig
from golem_blender.dressing.xpbd.stack import ClothStack
from golem_blender.dressing.xpbd.step import ClothState
from golem_blender.dressing.xpbd.surface import nearest_triangles
from golem_mcp.cloth_export import read_cloths

F32_TOL = 5.0e-4
#: A particle or vertex deeper than this inside the body counts as through it (1 mm of the file).
THROUGH_M = 1.0e-3


def read_glb(path):
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    document = json.loads(b[20 : 20 + n])
    at = 20 + n
    size = struct.unpack("<I", b[at : at + 4])[0]
    return document, b[at + 8 : at + 8 + size]


def accessor(document, binary, index):
    a = document["accessors"][index]
    v = document["bufferViews"][a["bufferView"]]
    dtype = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    at = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    out = np.frombuffer(binary, dtype=dtype, count=a["count"] * width, offset=at).reshape(a["count"], width)
    if a.get("normalized"):
        out = out / np.iinfo(out.dtype).max
    return out


def quat_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


class Skeleton:
    """The file's node tree and skin, in float64."""

    def __init__(self, document, binary, skin=0):
        self.nodes = document["nodes"]
        self.parent = {c: i for i, n in enumerate(self.nodes) for c in n.get("children", [])}
        s = document["skins"][skin]
        self.joints = s["joints"]
        self.ibm = (
            accessor(document, binary, s["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
        )

    def world(self, node, turned):
        n = self.nodes[node]
        q = turned.get(node, np.array(n.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64))
        m = np.eye(4)
        m[:3, :3] = quat_matrix(q) * np.array(n.get("scale", [1.0, 1.0, 1.0]))
        m[:3, 3] = n.get("translation", [0.0, 0.0, 0.0])
        return self.world(self.parent[node], turned) @ m if node in self.parent else m

    def skinning(self, turned):
        """(J, 4, 4): joint world matrix times inverse bind matrix."""
        return np.stack([self.world(j, turned) @ self.ibm[k] for k, j in enumerate(self.joints)])

    def turn(self, name, axis, degrees):
        node = next(i for i, n in enumerate(self.nodes) if n.get("name") == name)
        rest = np.array(self.nodes[node].get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
        half = np.radians(degrees) / 2
        spin = np.append(np.sin(half) * np.asarray(axis, dtype=np.float64), np.cos(half))
        return {node: quat_mul(rest, spin)}


def skin_points(mats, joints, weights, points):
    """Linear blend skinning of `points` (V, 3) by (J, 4, 4) matrices."""
    out = np.zeros_like(points, dtype=np.float64)
    for k in range(joints.shape[1]):
        m = mats[joints[:, k]]
        out += weights[:, k : k + 1] * (np.einsum("vij,vj->vi", m[:, :3, :3], points) + m[:, :3, 3])
    return out


def rig_of(index, cloth, solver, joint_count):
    a = {k: v.astype(np.float64) if v.dtype.kind == "f" else v.astype(np.int64) for k, v in cloth.arrays.items()}

    def get(path, shape, kind="f"):
        if path in a:
            return a[path]
        return np.zeros(shape, dtype=np.float64 if kind == "f" else np.int64)

    n = len(a["particles.rest"])
    # The file holds the skin surface once; a cloth that reads it reads the first `surface_triangles` of its triangles.
    surface = solver.surface.arrays if len(a.get("backstop.skin.row", ())) else {}
    reads = cloth.surface_triangles
    # The vertices the first `reads` triangles use are the first of the surface's: a cloth's rig holds only those.
    cut = int(surface["triangles"][:reads].max()) + 1 if surface else 0
    return ClothRig(
        name=cloth.name,
        joint_count=joint_count,
        cloth_index=index,
        rest=a["particles.rest"],
        inverse_mass=a["particles.inverseMass"],
        skin_joints=a["particles.pinJoints"],
        skin_weights=a["particles.pinWeights"],
        distance_pairs=a["constraints.distance.pairs"],
        distance_rest_m=a["constraints.distance.restLength"],
        distance_compliance=a["constraints.distance.compliance"],
        distance_colour_ends=a["constraints.distance.colourEnds"],
        bend_ids=get("constraints.bend.ids", (0, 4), "i"),
        bend_k=get("constraints.bend.weights", (0, 4)),
        bend_rest_m=get("constraints.bend.restResidual", (0, 3)),
        bend_compliance=get("constraints.bend.compliance", (0,)),
        bend_colour_ends=get("constraints.bend.colourEnds", (0,), "i"),
        tether_particle=a["constraints.tether.particle"],
        tether_anchor=a["constraints.tether.anchor"],
        tether_length_m=a["constraints.tether.maxLength"],
        max_distance_particle=get("maxDistance.particle", (0,), "i"),
        max_distance_m=get("maxDistance.radius", (0,)),
        backstop_particle=get("backstop.particle", (0,), "i"),
        backstop_offset_m=get("backstop.offset", (0,)),
        backstop_skin_row=get("backstop.skin.row", (0,), "i"),
        backstop_skin_standoff_m=get("backstop.skin.standoff", (0,)),
        backstop_surface_position=surface["position"][:cut].astype(np.float64) if surface else np.zeros((0, 3)),
        backstop_surface_joints=surface["joints"][:cut].astype(np.int64) if surface else np.zeros((0, 4), dtype=np.int64),
        backstop_surface_weights=surface["weights"][:cut].astype(np.float64) if surface else np.zeros((0, 4)),
        backstop_surface_triangle=surface["triangles"].astype(np.int64)[:reads]
        if surface
        else np.zeros((0, 3), dtype=np.int64),
        backstop_sim_row=get("backstop.sim.row", (0,), "i"),
        backstop_sim_cloth=get("backstop.sim.cloth", (0,), "i"),
        backstop_sim_triangle=get("backstop.sim.triangle", (0,), "i"),
        backstop_sim_weights=get("backstop.sim.weights", (0, 3)),
        backstop_sim_standoff_m=get("backstop.sim.standoff", (0,)),
        capsule_joint=get("colliders.capsules.joint", (0,), "i"),
        capsule_a=get("colliders.capsules.a", (0, 3)),
        capsule_b=get("colliders.capsules.b", (0, 3)),
        capsule_radius_a_m=get("colliders.capsules.radiusA", (0,)),
        capsule_radius_b_m=get("colliders.capsules.radiusB", (0,)),
        sphere_joint=get("colliders.spheres.joint", (0,), "i"),
        sphere_centre=get("colliders.spheres.centre", (0, 3)),
        sphere_radius_m=get("colliders.spheres.radius", (0,)),
        gravity_mps2=np.asarray(solver.gravity, dtype=np.float64),
        damping_per_s=float(solver.damping_per_s),
    ), n


def closest_signed(points, tri):
    """Signed distance from `points` (P, 3) to the triangles `tri` (T, 3, 3): the distance to the closest point of the
    mesh, negative when the point is behind the closest triangle's plane (inside, for outward windings). Exact (every
    triangle is tried), in chunks."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    out = np.empty(len(points))
    at = np.empty((len(points), 3))
    which = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), 32):
        p = points[start : start + 32, None, :]
        ap = p - a
        d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
        bp = p - b
        d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
        cp = p - c
        d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
        vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
        # Barycentric coordinates of the closest point (Ericson, Real-Time Collision Detection, 5.1.5), by region.
        with np.errstate(all="ignore"):
            denom = 1.0 / (va + vb + vc)
            v, w = vb * denom, vc * denom
        q = a + ab * v[..., None] + ac * w[..., None]
        # The region tests that the interior formula cannot answer: clamp by projecting onto edges and vertices.
        inside = (va >= 0) & (vb >= 0) & (vc >= 0)

        def edge(p0, p1, p=p):
            e = p1 - p0
            t = np.clip(((p - p0) * e).sum(-1) / (e * e).sum(-1), 0.0, 1.0)
            return p0 + e * t[..., None]

        best = np.where(inside[..., None], q, 0.0)
        bestd = np.where(inside, np.linalg.norm(p - q, axis=-1), np.inf)
        for p0, p1 in ((a, b), (b, c), (c, a)):
            e = edge(p0, p1)
            dist = np.linalg.norm(p - e, axis=-1)
            better = dist < bestd
            best = np.where(better[..., None], e, best)
            bestd = np.where(better, dist, bestd)
        k = bestd.argmin(axis=1)
        rows = np.arange(len(k))
        closest = best[rows, k]
        vec = points[start : start + 32] - closest
        sign = np.sign((vec * normal[k]).sum(-1))
        sign[sign == 0] = 1.0
        out[start : start + 32] = sign * bestd[rows, k]
        at[start : start + 32] = closest
        which[start : start + 32] = k
    return out, at, which, normal


def main():
    glb, dump_path = sys.argv[1], sys.argv[2]
    document, binary = read_glb(glb)
    solver, cloths = read_cloths(document, binary)
    skeleton = Skeleton(document, binary)
    joint_count = len(skeleton.joints)
    built = [rig_of(i, c, solver, joint_count) for i, c in enumerate(cloths)]
    rigs = [r for r, _ in built]
    triangles = [c.arrays["triangles"].astype(np.int64) for c in cloths]
    stack = ClothStack("fixture", rigs, triangles)
    sizes = [n for _, n in built]
    cut = np.concatenate([[0], np.cumsum(sizes)])

    records = json.loads(Path(dump_path).read_text())
    bevy = [np.concatenate([np.asarray(x, dtype=np.float64) for x in r["x"]]) for r in records]
    angles = [r["angle_deg"] for r in records]
    # The joint the dump turned: BONE and AXIS (x, y or z) in the environment, as dump.rs was given.
    name = os.environ.get("BONE", "mixamorig:Spine")
    axis = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}[os.environ.get("AXIS", "y")]

    def transforms(angle):
        m = skeleton.skinning(skeleton.turn(name, axis, angle) if angle else {})
        return m[None, :, :3, :]

    # Frame 0: the cloth at its settled positions, at rest; then the animation, one reference frame each.
    settled = np.concatenate([c.arrays["particles.settled"].astype(np.float64) for c in cloths])
    state = ClothState(settled[None], np.zeros_like(settled)[None])
    # `bevy`'s record 0 was taken after `settle` frames at rest from the same start; the reference does the same.
    rest_frames = records[0]["substeps"] // 8
    pose = stack.pose(transforms(0.0))
    for _ in range(rest_frames):
        state = stack.step_frame(state, pose, pose)
    previous = pose
    report = {"rest_frames": rest_frames, "frames": []}
    reference = [state.x[0].copy()]

    def picks(pose, x):
        """The triangle each skin row picks from the particles `x` (one array per cloth), at `pose`'s surface."""
        out = []
        for ci, rig in enumerate(rigs):
            if len(rig.backstop_skin_row):
                p = x[cut[ci] : cut[ci + 1]][rig.backstop_particle[rig.backstop_skin_row]]
                out.append(nearest_triangles(stack._index[ci], pose.backstop_surface, p[None])[0][0])
        return out

    faces = picks(pose, reference[0])
    switches = []
    jumps = []
    for k in range(1, len(records)):
        pose = stack.pose(transforms(angles[k]))
        now = picks(pose, reference[-1])
        switches.append(sum(int((a != b).sum()) for a, b in zip(now, faces, strict=True)))
        # A jump is a switch to a triangle that shares no vertex with the one before: another part of the surface.
        for rig, a, b in zip((r for r in rigs if len(r.backstop_skin_row)), now, faces, strict=True):
            t = rig.backstop_surface_triangle
            shares = (t[a][:, :, None] == t[b][:, None, :]).any(axis=(1, 2))
            jumps.append(int(((a != b) & ~shares).sum()))
        faces = now
        state = stack.step_frame(state, previous, pose)
        previous = pose
        reference.append(state.x[0].copy())
    for k, (ref, got) in enumerate(zip(reference, bevy, strict=True)):
        d = np.linalg.norm(ref - got, axis=1)
        report["frames"].append(
            {"frame": k, "max": float(d.max()), "p99": float(np.percentile(d, 99)), "mean": float(d.mean())}
        )
    report["pick_switches"] = switches
    report["pick_jumps"] = jumps
    print(
        f"pick switches (rows whose nearest triangle changed from the frame before): {sum(switches)} in total, "
        f"{sum(1 for s in switches if s)} of {len(switches)} frames, at most {max(switches)} in one; "
        f"{sum(jumps)} of them to a triangle that shares no vertex with the one before"
    )
    worst = max(report["frames"], key=lambda f: f["max"])
    last = report["frames"][-1]
    print(f"rest frames {rest_frames}; animation frames {len(records) - 1}; particles {len(reference[0])}")
    print(
        f"deviation reference vs bevy_drape (file units): frame 0 max {report['frames'][0]['max']:.2e}, "
        f"frame {last['frame']} max {last['max']:.2e} p99 {last['p99']:.2e} mean {last['mean']:.2e}; "
        f"worst over all frames {worst['max']:.2e} at frame {worst['frame']}; limit {F32_TOL:.0e}"
    )
    report["deviation_ok"] = last["max"] <= F32_TOL and worst["max"] <= F32_TOL

    # The body at the end of the animation, and the garments' render vertices.
    final = skeleton.skinning(skeleton.turn(name, axis, angles[-1]))
    rest = skeleton.skinning({})
    body_node = next(i for i, n in enumerate(document["nodes"]) if n.get("name") == "body")
    body_prim = document["meshes"][document["nodes"][body_node]["mesh"]]["primitives"][0]
    at = body_prim["attributes"]
    body_p = accessor(document, binary, at["POSITION"]).astype(np.float64)
    body_j = accessor(document, binary, at["JOINTS_0"]).astype(np.int64)
    body_w = accessor(document, binary, at["WEIGHTS_0"]).astype(np.float64)
    body_i = accessor(document, binary, body_prim["indices"])[:, 0].astype(np.int64).reshape(-1, 3)
    posed = skin_points(final, body_j, body_w, body_p)
    body_tri = posed[body_i]
    # The mesh's winding decides the sign: a point far outside must be positive.
    far = np.array([[100.0, 100.0, 100.0]])
    flipped = closest_signed(far, body_tri)[0][0] < 0
    if flipped:
        body_tri = body_tri[:, ::-1]
    print(f"body mesh {len(body_p)} vertices, {len(body_i)} triangles")

    names = [n for n in (document["nodes"][j].get("name") for j in skeleton.joints)]
    out = {"deviation": report, "penetration": {}}
    for label, x in (("reference", reference[-1]), ("bevy_drape", bevy[-1])):
        out["penetration"][label] = {}
        if os.environ.get("ONLY_INSPECT"):
            continue
        for ci, cloth in enumerate(cloths):
            a = cloth.arrays
            node = document["nodes"][cloth.node]
            prim = document["meshes"][node["mesh"]]["primitives"][0]["attributes"]
            pos = accessor(document, binary, prim["POSITION"]).astype(np.float64)
            vj = accessor(document, binary, prim["JOINTS_0"]).astype(np.int64)
            vw = accessor(document, binary, prim["WEIGHTS_0"]).astype(np.float64)
            idx = (
                accessor(document, binary, document["meshes"][node["mesh"]]["primitives"][0]["indices"])[:, 0]
                .astype(np.int64)
                .reshape(-1, 3)
            )
            xs = x[cut[ci] : cut[ci + 1]]
            vertices = skin_points(final, vj, vw, pos)  # the skinned ones, and the control
            control = vertices.copy()
            particle, tri = a["binding.particle"], a["binding.triangle"]
            none = np.uint32(0xFFFFFFFF)
            tris = a["triangles"].astype(np.int64)
            for v in np.nonzero(particle != none)[0]:
                vertices[v] = xs[particle[v]]
            for v in np.nonzero((particle == none) & (tri != none))[0]:
                pa, pb, pc = xs[tris[tri[v]]]
                n = np.cross(pb - pa, pc - pa)
                n /= np.linalg.norm(n)
                w = a["binding.barycentric"][v].astype(np.float64)
                vertices[v] = w[0] * pa + w[1] * pb + w[2] * pc + n * float(a["binding.offset"][v])
            sets = {"particles": xs, "render vertices": vertices}
            if label == "reference":
                sets["control (no cloth, skinned)"] = control
            for what, pts in sets.items():
                depth = closest_signed(pts, body_tri)[0]
                inside = depth < -THROUGH_M
                row = {
                    "count": len(pts),
                    "through": int(inside.sum()),
                    "max_depth": float(-depth.min()),
                    "p99_depth_of_through": float(np.percentile(-depth[inside], 99)) if inside.any() else 0.0,
                }
                if what == "render vertices":
                    row["triangles_with_a_vertex_through"] = int(inside[idx].any(axis=1).sum())
                    row["triangles"] = len(idx)
                    # The surface between the vertices: each triangle's centroid and its three edge midpoints.
                    t = pts[idx]
                    samples = np.concatenate(
                        [t.mean(axis=1), (t[:, 0] + t[:, 1]) / 2, (t[:, 1] + t[:, 2]) / 2, (t[:, 2] + t[:, 0]) / 2]
                    )
                    sd = closest_signed(samples, body_tri)[0]
                    deep = sd < -THROUGH_M
                    row["surface_samples_through"] = int(deep.sum())
                    row["surface_samples"] = len(samples)
                    row["surface_max_depth"] = float(-sd.min())
                    row["triangles_with_a_sample_through"] = int(deep.reshape(4, -1).any(axis=0).sum())
                    hit = samples[deep]
                    if len(hit):
                        row["surface_through_box"] = [
                            [round(float(c), 4) for c in hit.min(axis=0)],
                            [round(float(c), 4) for c in hit.max(axis=0)],
                        ]
                if inside.any():
                    worst = np.nonzero(inside)[0][np.argsort(depth[inside])[:5]]
                    row["deepest"] = [
                        {"at": [round(float(c), 4) for c in pts[i]], "depth": round(float(-depth[i]), 5)} for i in worst
                    ]
                    # Where: the body vertex nearest each through point, and the joint that carries it most.
                    near = [int(np.argmin(np.linalg.norm(posed - pts[i], axis=1))) for i in np.nonzero(inside)[0]]
                    carriers = names_of(body_j[near], body_w[near], names)
                    row["body_joints_under"] = carriers
                    row["y_range"] = [
                        round(float(pts[inside][:, 1].min()), 4),
                        round(float(pts[inside][:, 1].max()), 4),
                    ]
                    row["x_range"] = [
                        round(float(pts[inside][:, 0].min()), 4),
                        round(float(pts[inside][:, 0].max()), 4),
                    ]
                out["penetration"][label][f"{cloth.name}: {what}"] = row
                print(
                    f"{label:11s} {cloth.name:18s} {what:28s} {row['through']:4d} of {row['count']:4d} through"
                    f" (> {THROUGH_M * 1000:.0f} mm), max depth {row['max_depth'] * 1000:.1f} mm"
                    + (
                        f", {row['triangles_with_a_vertex_through']} of {row['triangles']} triangles by a vertex, "
                        f"{row['triangles_with_a_sample_through']} by a sample (max {row['surface_max_depth'] * 1000:.1f} mm, "
                        f"{row['surface_samples_through']} of {row['surface_samples']} samples), box {row.get('surface_through_box')}"
                        if "triangles" in row
                        else ""
                    )
                    + (f"; under: {row['body_joints_under']}; y {row['y_range']}" if inside.any() else "")
                )
    rest_tri = skin_points(rest, body_j, body_w, body_p)[body_i]
    if flipped:
        rest_tri = rest_tri[:, ::-1]
    inspect(
        stack,
        cloths,
        rigs,
        cut,
        reference[-1],
        transforms(angles[-1]),
        transforms(0.0),
        reference[0],
        body_tri,
        rest_tri,
        out,
    )
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1))


def inspect(stack, cloths, rigs, cut, x_end, mats_end, mats_rest, x_rest, body_tri, rest_tri, out):
    """The skirt's particles that are through the body at the end: what holds each one, and where the backstop
    surface they lean on is, against the body, at rest and after the turn."""
    rig = rigs[0]
    xs = x_end[cut[0] : cut[1]]
    depth, _, _, _ = closest_signed(xs, body_tri)
    through = np.nonzero(depth < -THROUGH_M)[0]
    report = {}
    for label, mats in (("rest", mats_rest), ("turned", mats_end)):
        tri_now = rest_tri if label == "rest" else body_tri
        pose = stack.pose(mats)
        rows = rig.backstop_particle.size
        s = pose.backstop_position[0][:rows]
        n = pose.backstop_normal[0][:rows]
        p = (x_rest if label == "rest" else x_end)[cut[0] : cut[1]][rig.backstop_particle]
        slack = ((p - s) * n).sum(-1) + rig.backstop_offset_m
        sd, _, k, tri_normal = closest_signed(s, tri_now)
        cos = (n * tri_normal[k]).sum(-1)
        report[label] = {
            "backstop_rows": int(rows),
            "surface_point_to_body_mm_p50_p99_max": [
                round(float(v) * 1000, 2)
                for v in (np.percentile(np.abs(sd), 50), np.percentile(np.abs(sd), 99), np.abs(sd).max())
            ],
            "surface_point_inside_body_rows": int((sd < -THROUGH_M).sum()),
            "normal_vs_body_normal_cos_p1_p50": [
                round(float(v), 3) for v in (np.percentile(cos, 1), np.percentile(cos, 50))
            ],
            "rows_violating_their_half_space": int((slack < -1e-6).sum()),
            "offset_mm_min_max": [
                round(float(v) * 1000, 2) for v in (rig.backstop_offset_m.min(), rig.backstop_offset_m.max())
            ],
        }
        if label == "turned":
            held = []
            for i in through:
                row = np.nonzero(rig.backstop_particle == i)[0]
                held.append(
                    {
                        "particle": int(i),
                        "depth_mm": round(float(-depth[i]) * 1000, 2),
                        "at": [round(float(c), 4) for c in xs[i]],
                        "pinned": bool(rig.inverse_mass[i] == 0.0),
                        "backstop_row": int(row[0]) if len(row) else None,
                        "half_space_slack_mm": round(float(slack[row[0]]) * 1000, 2) if len(row) else None,
                        "surface_point_depth_mm": round(float(-sd[row[0]]) * 1000, 2) if len(row) else None,
                        "normal_vs_body_normal_cos": round(float(cos[row[0]]), 3) if len(row) else None,
                    }
                )
            report["through_particles"] = held
    out["inspect"] = report
    print(json.dumps(report, indent=1))


def names_of(joints, weights, names):
    """The joints that carry the most weight under a set of body vertices, as `name: share`."""
    total = {}
    for jr, wr in zip(joints, weights, strict=True):
        for j, w in zip(jr, wr, strict=True):
            total[names[j]] = total.get(names[j], 0.0) + float(w)
    s = sum(total.values())
    return {k: round(v / s, 2) for k, v in sorted(total.items(), key=lambda kv: -kv[1])[:3]}


if __name__ == "__main__":
    main()
