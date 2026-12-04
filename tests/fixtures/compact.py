"""Compacts a dressed GLB that golem_mcp wrote, for use as a test fixture. Standard library only.

    python3 compact.py IN.glb OUT.glb

It does three things and nothing else:

1. drops the body's mesh (the node stays, so the skeleton, the skin and every joint are unchanged), because the
   runtime never reads it and it is more than half the file;
2. drops every accessor and buffer view that nothing reaches, and renumbers the rest, in the glTF's own arrays
   and in the `DARKINC_xpbd_cloth` extension's accessor indices (every integer of the extension is an accessor
   index except `node`, `layer`, `skin`, `particles.count` and `backstop.skin.surfaceTriangles`, and the root
   `surface` block's `skin` and constants);
3. drops the empty `children` lists that golem's test body writes (they are a validator error of that body, not
   of the export).

Every byte of the garments' attributes and of the extension's arrays is copied as it was.
"""

import json
import struct
import sys

EXT = "DARKINC_xpbd_cloth"
KEEP = {("node",), ("layer",), ("skin",), ("particles", "count"), ("name",), ("backstop", "skin", "surfaceTriangles")}
SURFACE_KEEP = {("skin",), ("pickQuantum",), ("vertexNormalAreaMin",)}


def read(path):
    data = open(path, "rb").read()
    length = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20 : 20 + length])
    bin_at = 20 + length
    bin_length = struct.unpack("<I", data[bin_at : bin_at + 4])[0]
    return doc, data[bin_at + 8 : bin_at + 8 + bin_length]


def walk(node, path, fn):
    """Applies fn(path, value) to every integer leaf of a cloth, in place, and returns the new tree."""
    if isinstance(node, dict):
        return {k: walk(v, path + (k,), fn) for k, v in node.items()}
    if isinstance(node, bool) or not isinstance(node, int):
        return node
    return fn(path, node)


def main(src, dst):
    doc, blob = read(src)
    body = next(n for n in doc["nodes"] if n.get("name") == "body")
    dropped = body.pop("mesh")
    body.pop("skin")
    doc["meshes"].pop(dropped)
    for node in doc["nodes"]:
        if "mesh" in node and node["mesh"] > dropped:
            node["mesh"] -= 1
        if node.get("children") == []:
            del node["children"]

    used = set()
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            used.update(prim["attributes"].values())
            used.add(prim["indices"])
    for skin in doc["skins"]:
        used.add(skin["inverseBindMatrices"])
    surface = doc["extensions"][EXT].get("surface", {})
    walk(surface, (), lambda p, v: used.add(v) if p not in SURFACE_KEEP else v)
    for cloth in doc["extensions"][EXT]["cloths"]:
        walk(
            {k: v for k, v in cloth.items() if k not in ("name",)},
            (),
            lambda p, v: used.add(v) if p not in KEEP else v,
        )
    order = sorted(used)
    new_acc = {old: i for i, old in enumerate(order)}

    views = sorted({doc["accessors"][a]["bufferView"] for a in order})
    image_views = [img["bufferView"] for img in doc.get("images", [])]
    views = sorted(set(views) | set(image_views))
    new_view = {old: i for i, old in enumerate(views)}

    out = bytearray()
    offsets = {}
    for old in views:
        view = doc["bufferViews"][old]
        while len(out) % 4:
            out.append(0)
        offsets[old] = len(out)
        start = view.get("byteOffset", 0)
        out += blob[start : start + view["byteLength"]]
    doc["bufferViews"] = [
        {**doc["bufferViews"][old], "buffer": 0, "byteOffset": offsets[old]} for old in views
    ]
    accessors = []
    for old in order:
        acc = dict(doc["accessors"][old])
        acc["bufferView"] = new_view[acc["bufferView"]]
        accessors.append(acc)
    doc["accessors"] = accessors
    for img in doc.get("images", []):
        img["bufferView"] = new_view[img["bufferView"]]
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            prim["attributes"] = {k: new_acc[v] for k, v in prim["attributes"].items()}
            prim["indices"] = new_acc[prim["indices"]]
    for skin in doc["skins"]:
        skin["inverseBindMatrices"] = new_acc[skin["inverseBindMatrices"]]
    surface.update(walk(surface, (), lambda p, v: new_acc[v] if p not in SURFACE_KEEP else v))
    for cloth in doc["extensions"][EXT]["cloths"]:
        renumbered = walk(cloth, (), lambda p, v: new_acc[v] if p not in KEEP else v)
        cloth.clear()
        cloth.update(renumbered)
    while len(out) % 4:
        out.append(0)
    doc["buffers"] = [{"byteLength": len(out)}]

    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(out)
    with open(dst, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(out), b"BIN\0") + bytes(out))
    print(f"{dst}: {total} bytes, {len(order)} accessors, {len(views)} buffer views")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
