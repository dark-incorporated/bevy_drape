# Fixtures

Two dressed GLBs that `Ladvien/golem_mcp`'s own worker wrote with its `DARKINC_xpbd_cloth` writer, and the two scripts
that made them. Nothing here is hand-edited.

| File | Bytes | sha256 | Outfit | Cloths (particles) |
|---|---|---|---|---|
| `cape.glb` | 279,236 | `f9d01f5a390588105c6d3e30ea206e18f938e09959314ed329009d93d84776aa` | cape | `garment_0_cape` (204) |
| `skirt_cape.glb` | 851,128 | `176a8e66aab0eec2c971b324adde9d3b6ddb05def506969cb031e8a3a1d84e99` | skirt, then cape | `garment_0_skirt` (392), `garment_1_cape` (204); the cape's backstop reads 23 rows of the skirt |

Almost 60% of each file is one 181,178-byte PNG (the cotton base colour), which is how golem writes it.

## Provenance

- **Writer:** `Ladvien/golem_mcp` at `3af259f` (branch `feat/backstop-triangles`, issue #137): spec version 2.0, whose
  backstop rows on the skin name the body triangle they were drafted on. The files were written twice, from that commit,
  and came out byte for byte the same. They replace the spec 1.0 files of `2a46183`; the reader refuses 1.0 by name.
  If the merged writer differs from that commit, regenerate and replace the two sha256 values above.
- **Body:** the evaluator's `regular_male`, put in a GLB by `write_body_glb` of golem's `tests/test_dressing.py`: scaled by
  0.55, turned 30 degrees about the vertical, Y up, 22 joints. The fixtures' gravity is therefore `(0, -5.3955, 0)`
  (9.81 x 0.55).
- **Script:** `make_fixture.py` in this directory, run from a golem checkout at that commit:

  ```sh
  PYTHONPATH=src:blender/src:blender/_evaluate/dressing:tests .venv/bin/python make_fixture.py OUT_DIR
  ```

  It sets `simulate.SIMULATED` to the cape, the skirt and the dress before calling `dressing_worker.run`, because
  `dress_character` does not simulate any family yet (the owner's rollout is a later PR). Material cotton, no palette,
  seed 0, no style.
- **Compaction:** `compact.py` (standard library only) turns each of those GLBs (643,960 and 1,215,908 bytes) into the file
  here: it drops the body's mesh (the node, the skeleton and the skin stay), drops every accessor and buffer view nothing
  reaches, renumbers the rest (in the glTF and in the extension), and drops the empty `children` lists golem's test body
  writes. Every byte of the garments and of the extension's arrays is copied.

  ```sh
  python3 compact.py OUT_DIR/cape.glb cape.glb
  python3 compact.py OUT_DIR/skirt_cape.glb skirt_cape.glb
  ```

## What they cover

`cape.glb`: a pinned row, tethers, a backstop, 20 capsules, a settled state, and a binding of 204 render vertices that are
all particles. `skirt_cape.glb` adds a skirt of 3393 render vertices (some are particles, some sit on a proxy triangle by
barycentric coordinates and an offset, the rest are skinned by the CPU) and the cape's `backstop.sim` rows. Both carry the backstop's skin rows (`backstop.skin.*`, 115 on the cape and 364 on the skirt) and the body
triangles' corner vertices (`backstop.surface.*`).
