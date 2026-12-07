#!/usr/bin/env python3
"""The garment bones' parity check: drives every garment bone again from the file's `bones` block, in numpy, and
compares with the matrices `examples/dump.rs` read off Bevy's skin.

    cargo run --release --example dump -- glb=tests/fixtures/cape.glb out=/tmp/cape.json bone=mixamorig:Spine
    python3 tests/bones_parity.py tests/fixtures/cape.glb /tmp/cape.json

Written apart from the Rust: it reads the GLB by hand, and fits each bone's rotation by the singular value
decomposition the spec gives (DARKINC_xpbd_cloth 4.0, "The garment bones"; shape matching, Bender et al. 2014,
DOI 10.1111/cgf.12346, p. 10), where the crate solves Horn's quaternion eigenproblem (DOI 10.1364/JOSAA.4.000629).
For every recorded frame and every bone `g`, from that frame's particles `x`:

    p = x[particle[g]],  M = sum_k (x[s_k] - p) r_k^T,  M = U S V^T,  R = U diag(1, 1, det(U V^T)) V^T,
    skinning = [R | p - R b],  b = the translation of inverse(inverseBindMatrix[slot of g]).

It prints and checks, per cloth, over every frame:

  1. the bone matrices: Bevy's (`GlobalTransform` times inverse bind, after propagation) against numpy's, the
     translation in file units and the rotation angle of `R_bevy R_numpy^T` in radians; both at most `MATRIX_TOL_M`
     and `MATRIX_TOL_RAD`;
  2. the garment's vertices skinned as the shader skins them (`sum_k w_k J[j_k] v` over the mesh's `JOINTS_0` and
     `WEIGHTS_0`), with Bevy's matrices against with numpy's bone matrices (body joints from the dump in both): at most
     `VERTEX_TOL_M`;
  3. (reported, not checked) the skinned vertices against the render vertices the removed CPU rewrite placed from the
     `binding` (a particle; a proxy triangle's barycentric point plus `offset` along its unit normal; or, bound to
     nothing, the vertex's own skin): the 95th percentile and the worst, against golem's bone budget (4 mm, 15 mm).

Exit status 1 if a checked limit is exceeded. Needs numpy only.
"""

import json
import struct
import sys

import numpy as np

EXTENSION = "DARKINC_xpbd_cloth"
STENCIL_MAX = 24
NONE = 0xFFFFFFFF
# Acceptance limits of bevy_drape #8 (the parity tolerance of golem_mcp #279): file units (the fixtures' are metres) and
# radians.
MATRIX_TOL_M = 1e-5
MATRIX_TOL_RAD = 1e-5
VERTEX_TOL_M = 1e-5
# golem_mcp docs/plans/garment-bones.md: the skinning budget the bones were measured against, metres.
BUDGET_P95_M = 4e-3
BUDGET_WORST_M = 15e-3

COMPONENTS = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    data = open(path, "rb").read()
    json_len = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + json_len])
    bin_at = 20 + json_len
    bin_len = struct.unpack_from("<I", data, bin_at)[0]
    return doc, data[bin_at + 8 : bin_at + 8 + bin_len]


def accessor(doc, blob, index):
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    assert "byteStride" not in view, "tightly packed views only"
    width = WIDTH[a["type"]]
    dtype = np.dtype("<" + COMPONENTS[a["componentType"]])
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    values = np.frombuffer(blob, dtype=dtype, count=a["count"] * width, offset=start)
    return values.reshape(a["count"], width) if width > 1 else values.copy()


def bone_matrices(x, bones, binds):
    """Numpy's skinning matrix of every bone, (G, 4, 4), from the particles `x` (N, 3) in float64."""
    out = np.zeros((len(bones["particle"]), 4, 4))
    for g, particle in enumerate(bones["particle"]):
        count = bones["count"][g]
        stencil = bones["stencil"][g, :count]
        rest = bones["rest"][g, :count]
        p = x[particle]
        m = (x[stencil] - p).T @ rest
        u, _, vt = np.linalg.svd(m)
        fix = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
        r = u @ fix @ vt
        out[g, :3, :3] = r
        out[g, :3, 3] = p - r @ binds[g]
        out[g, 3, 3] = 1.0
    return out


def skin(mats, position, joints, weights):
    """The shader's linear blend: sum_k w_k J[j_k] v, (V, 3)."""
    homogeneous = np.concatenate([position, np.ones((len(position), 1))], axis=1)
    total = np.zeros((len(position), 3))
    for k in range(4):
        moved = np.einsum("vij,vj->vi", mats[joints[:, k]], homogeneous)[:, :3]
        total += weights[:, k : k + 1] * moved
    return total


def binding_positions(x, cloth, body_skinned):
    """Where the removed CPU rewrite put each render vertex."""
    out = body_skinned.copy()
    particle, triangle = cloth["binding_particle"], cloth["binding_triangle"]
    on_particle = particle != NONE
    out[on_particle] = x[particle[on_particle]]
    on_triangle = (~on_particle) & (triangle != NONE)
    tris = cloth["triangles"][triangle[on_triangle]]
    a, b, c = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    w = cloth["barycentric"][on_triangle]
    out[on_triangle] = a * w[:, :1] + b * w[:, 1:2] + c * w[:, 2:3] + n * cloth["offset"][on_triangle][:, None]
    return out


def main():
    glb, dump = sys.argv[1], sys.argv[2]
    doc, blob = read_glb(glb)
    records = json.load(open(dump))
    ext = doc["extensions"][EXTENSION]
    failed = False
    for index, entry in enumerate(ext["cloths"]):
        get = lambda path: accessor(doc, blob, eval_path(entry, path))  # noqa: E731
        skin_joints = doc["skins"][entry["skin"]]["joints"]
        ibm = accessor(doc, blob, doc["skins"][entry["skin"]]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        ibm = ibm.astype(np.float64)
        nodes = get("bones.node")
        slots = np.array([skin_joints.index(int(n)) for n in nodes])
        bones = {
            "particle": get("bones.particle").astype(np.int64),
            "count": get("bones.stencilCount").astype(np.int64),
            "stencil": get("bones.stencil").astype(np.int64).reshape(-1, STENCIL_MAX),
            "rest": get("bones.stencilRest").astype(np.float64).reshape(-1, STENCIL_MAX, 3),
        }
        binds = np.linalg.inv(ibm[slots])[:, :3, 3]
        primitive = doc["meshes"][doc["nodes"][entry["node"]]["mesh"]]["primitives"][0]["attributes"]
        position = accessor(doc, blob, primitive["POSITION"]).astype(np.float64)
        joints = accessor(doc, blob, primitive["JOINTS_0"]).astype(np.int64)
        weights = accessor(doc, blob, primitive["WEIGHTS_0"]).astype(np.float64)
        cloth = {
            "binding_particle": get("binding.particle"),
            "binding_triangle": get("binding.triangle"),
            "barycentric": get("binding.barycentric").astype(np.float64),
            "offset": get("binding.offset").astype(np.float64),
            "triangles": get("triangles").astype(np.int64),
        }
        on_bones = np.isin(joints, slots) & (weights > 0)
        body_only = ~on_bones.any(axis=1)
        worst_t, worst_r, worst_v = 0.0, 0.0, 0.0
        fidelity = []
        for record in records:
            x = np.asarray(record["x"][index], dtype=np.float64)
            drawn = np.asarray(record["joints"][index], dtype=np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
            ours = bone_matrices(x, bones, binds)
            theirs = drawn[slots]
            worst_t = max(worst_t, float(np.abs(theirs[:, :3, 3] - ours[:, :3, 3]).max()))
            relative = theirs[:, :3, :3] @ ours[:, :3, :3].transpose(0, 2, 1)
            cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
            # The angle of a rotation near the identity, from its skew part: arccos loses half the digits there.
            skew = np.stack(
                [relative[:, 2, 1] - relative[:, 1, 2], relative[:, 0, 2] - relative[:, 2, 0],
                 relative[:, 1, 0] - relative[:, 0, 1]], axis=1)
            angle = np.arctan2(np.linalg.norm(skew, axis=1) / 2.0, cosine)
            worst_r = max(worst_r, float(angle.max()))
            replaced = drawn.copy()
            replaced[slots] = ours
            by_bevy = skin(drawn, position, joints, weights)
            by_numpy = skin(replaced, position, joints, weights)
            worst_v = max(worst_v, float(np.linalg.norm(by_bevy - by_numpy, axis=1).max()))
            old = binding_positions(x, cloth, by_bevy)
            fidelity.append(np.linalg.norm(by_bevy - old, axis=1)[~body_only])
        fidelity = np.concatenate(fidelity)
        p95, worst = float(np.percentile(fidelity, 95)), float(fidelity.max())
        print(
            f"{entry['name']}: {len(nodes)} bones, {len(records)} frames; bone matrices: translation {worst_t:.2e}, "
            f"rotation {worst_r:.2e} rad; skinned vertices {worst_v:.2e}; against the CPU rewrite "
            f"({int((~body_only).sum())} vertices on bones): P95 {p95 * 1e3:.3f} mm, worst {worst * 1e3:.3f} mm "
            f"(budget {BUDGET_P95_M * 1e3:.0f}, {BUDGET_WORST_M * 1e3:.0f})"
        )
        if worst_t > MATRIX_TOL_M or worst_r > MATRIX_TOL_RAD or worst_v > VERTEX_TOL_M:
            print(f"  FAIL: past {MATRIX_TOL_M} m, {MATRIX_TOL_RAD} rad or {VERTEX_TOL_M} m")
            failed = True
    sys.exit(1 if failed else 0)


def eval_path(entry, path):
    node = entry
    for key in path.split("."):
        node = node[key]
    return node


if __name__ == "__main__":
    main()
