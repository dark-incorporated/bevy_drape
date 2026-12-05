# Fixtures

Three dressed GLBs that `Ladvien/golem_mcp`'s own worker wrote with its `DARKINC_xpbd_cloth` writer, and the two scripts
that made them. Nothing here is hand-edited.

| File | Bytes | sha256 | Outfit | Cloths (particles) |
|---|---|---|---|---|
| `cape.glb` | 634,640 | `9a566f633ec50aed36925308ba22942238c0fd0908a32c4489ddcd36c1cae5cb` | cape | `garment_0_cape` (204) |
| `skirt_cape.glb` | 1,305,636 | `755e14d846211a51d6471801fe74e77196684bc9a5066c41564280262d28413f` | skirt, then cape | `garment_0_skirt` (392), `garment_1_cape` (204); the cape's backstop reads 23 rows of the skirt |
| `traveller.glb` | 1,779,924 | `00aaaa3502d41be6b85a227882ea6efd4e2ccf3534851d2d0796e36af4952078` | top, jacket, cape | `garment_2_cape` (204); the top and the jacket are skinned, so the cape's skin surface is the body, the top and the jacket |

Most of each file is the skin surface (the body, and the skinned layers below a cloth, once) and one 181,178-byte PNG (the cotton base colour), which is how golem writes it.

## Provenance

- **Writer:** `Ladvien/golem_mcp` at `ba87903` (branch `feat/pick-blend`, issue #145): spec version 3.0. The file
  holds the skin surface once (the root `surface` block, with `pickBand`) and each cloth names how many of its first
  triangles it reads (`backstop.skin.surfaceTriangles`); a row names no triangle, its plane is the weighted mean of the
  planes of the triangles within `pickBand` of the nearest, found each frame. The reader refuses 2.0 by
  name. If the merged writer differs from that commit, regenerate and replace the sha256 values above.
- **Body:** the evaluator's `regular_male`, put in a GLB by `write_body_glb` of golem's `tests/test_dressing.py`: scaled by
  0.55, turned 30 degrees about the vertical, Y up, 22 joints. The fixtures' gravity is therefore `(0, -5.3955, 0)`
  (9.81 x 0.55).
- **Script:** `make_fixture.py` in this directory, run from a golem checkout at that commit:

  ```sh
  PYTHONPATH=src:blender/src:blender/_evaluate/dressing:tests .venv/bin/python make_fixture.py OUT_DIR
  ```

  It sets `simulate.SIMULATED` to the cape, the skirt and the dress before calling `dressing_worker.run`, because
  `dress_character` does not simulate any family yet (the owner's rollout is a later PR); the top and the jacket of
  `traveller.glb` stay skinned. Material cotton, no palette,
  seed 0, no style.
- **Compaction:** `compact.py` (standard library only) turns each of those GLBs (999,364, 1,670,412 and 2,144,688 bytes) into the file
  here: it drops the body's mesh (the node, the skeleton and the skin stay), drops every accessor and buffer view nothing
  reaches, renumbers the rest (in the glTF and in the extension), and drops the empty `children` lists golem's test body
  writes. Every byte of the garments and of the extension's arrays is copied.

  ```sh
  python3 compact.py OUT_DIR/cape.glb cape.glb
  python3 compact.py OUT_DIR/skirt_cape.glb skirt_cape.glb
  python3 compact.py OUT_DIR/traveller.glb traveller.glb
  ```

## What they cover

`cape.glb`: a pinned row, tethers, a backstop, 20 capsules, a settled state, and a binding of 204 render vertices that are
all particles. `skirt_cape.glb` adds a skirt of 3393 render vertices (some are particles, some sit on a proxy triangle by
barycentric coordinates and an offset, the rest are skinned by the CPU) and the cape's `backstop.sim` rows. All carry the backstop's skin rows (`backstop.skin.*`) and the file's one skin surface (`surface`; the cape and the skirt read its first triangles, the cape of `skirt_cape.glb` reads more of it than the skirt). `traveller.glb` is the case the pick is for: the cape's surface includes the jacket's sleeves.
