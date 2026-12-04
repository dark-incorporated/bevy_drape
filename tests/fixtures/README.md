# Fixtures

Two dressed GLBs that `Ladvien/golem_mcp`'s own worker wrote with its `DARKINC_xpbd_cloth` writer, and the two scripts
that made them. Nothing here is hand-edited.

| File | Bytes | sha256 | Outfit | Cloths (particles) |
|---|---|---|---|---|
| `cape.glb` | 275,604 | `d61b18e5cbe2fe80c318691d4cd54c968ef762b22806ff87f0a05d0b3452e052` | cape | `garment_0_cape` (204) |
| `skirt_cape.glb` | 840,292 | `62e3c1bf448e8c609b249e51129bbd2c6730fa1ca628c422a4ade4b68cea10f4` | skirt, then cape | `garment_0_skirt` (392), `garment_1_cape` (204); the cape's backstop reads 23 rows of the skirt |

Almost 60% of each file is one 181,178-byte PNG (the cotton base colour), which is how golem writes it.

## Provenance

- **Writer:** `Ladvien/golem_mcp` at `2a46183` (branch `feat/cloth-export`: `f453675`, the writer, then `2a46183`, the worker
  drafting every outfit through `dressed()`).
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
- **Compaction:** `compact.py` (standard library only) turns each of those GLBs (640,324 and 1,205,068 bytes) into the file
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
barycentric coordinates and an offset, the rest are skinned by the CPU) and the cape's `backstop.sim` rows.
