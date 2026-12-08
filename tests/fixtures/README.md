# Fixtures

Three dressed GLBs that `Ladvien/golem_mcp`'s own worker wrote with its `DARKINC_xpbd_cloth` writer, and the two scripts
that made them. Nothing here is hand-edited.

| File | Bytes | sha256 | Outfit | Cloths (particles, garment bones) |
|---|---|---|---|---|
| `cape.glb` | 737,684 | `41611f23aab02baf459fb18b31c40271e9fab774f5826109f9015e4c5de9167c` | cape | `garment_0_cape` (317, 79); the cloth skin has 101 joints |
| `skirt_cape.glb` | 1,419,184 | `a0fe2f719fb97f97010a4fa6c9da3130947787f17ea95582a37a862c0db2b612` | skirt, then cape | `garment_0_skirt` (392, 112), `garment_1_cape` (204, 51); the cape's backstop reads 23 rows of the skirt; the cloth skin has 185 joints |
| `traveller.glb` | 1,816,828 | `ffbfd25bf0605306aebbeb2c1451e529b9d42c6edac95039bc5da506c2c6855b` | top, jacket, cape | `garment_2_cape` (204, 51); the top and the jacket are skinned, so the cape's skin surface is the body, the top and the jacket; the cloth skin has 73 joints |

Most of each file is the skin surface (the body, and the skinned layers below a cloth, once) and one 181,178-byte PNG (the cotton base colour), which is how golem writes it.

## Provenance

- **Writer:** `Ladvien/golem_mcp` `adf4ec40` (branch `fix/hand-collider-241`, issue #241) merged with `26ae350d`
  (branch `fix/groove-plane-321`, spec 4.1), with the hand fit of `e9c2c875` (the thumb wide enough for the proxy's
  triangles to wrap) and the spec 4.2 export that the #241 golem PR carries: spec version 4.2, whose capsules have a
  radius at each end (`radiusA`, `radiusB`), and each hand is fitted as four tapered capsules (three from wrist spheres
  to fingertip spheres across the hand, and the thumb) where 4.1 had three round ones, so every cloth holds 30
  capsules (was 28). The draft's settled state is that collider set's. The cloth step was solved through `golem_drape` built against
  this crate's `fix/tapered-capsules-241` branch (`8c18eda`), on big with golem's own venv. Spec 4.1 (issue #321) stands
  a skin row's plane off a groove's walls, a wall's share of the offset fading from 75 to 90 degrees off the row's
  normal. Spec 4.0 (`ac3d4ae`, issue #275) added the garment bones (`bones`: each bone's node, its particle, and a
  stencil of up to 24 particles with their offsets at the draft), and every simulated garment's mesh is skinned to one
  cloth skin: the body's 22 joints, then each cloth's `gb_` bones in layer order. The skin surface is held once (the
  root `surface` block, with `pickBand`) and each cloth names how many of its first triangles it reads
  (`backstop.skin.surfaceTriangles`). The reader refuses 4.1 and older by name (`spec_version_superseded`). If the
  merged writer differs from that tree, regenerate and replace the sha256 values above.
- **Body:** the evaluator's `regular_male`, put in a GLB by `write_body_glb` of golem's `tests/test_dressing.py`: scaled by
  0.55, turned 30 degrees about the vertical, Y up, 22 joints. The fixtures' gravity is therefore `(0, -5.3955, 0)`
  (9.81 x 0.55).
- **Script:** `make_fixture.py` in this directory, run from a golem checkout at that commit:

  ```sh
  PYTHONPATH=src:blender/src:blender/_evaluate/dressing:tests .venv/bin/python make_fixture.py OUT_DIR
  ```

  It sets `simulate.SIMULATED` to the cape, the skirt and the dress before calling `dressing_worker.run`, as golem's
  PR E did for its end-to-end check; the top and the jacket of `traveller.glb` stay skinned. Material cotton, no
  palette, seed 0, no style.
- **Compaction:** `compact.py` (standard library only) turns each of those GLBs (1,102,404, 1,783,980 and 2,181,588 bytes) into the file
  here: it drops the body's mesh (the node, the skeleton and the skin stay), drops every accessor and buffer view nothing
  reaches, renumbers the rest (in the glTF and in the extension), and drops the empty `children` lists golem's test body
  writes. Every byte of the garments and of the extension's arrays is copied.

  ```sh
  python3 compact.py OUT_DIR/cape.glb cape.glb
  python3 compact.py OUT_DIR/skirt_cape.glb skirt_cape.glb
  python3 compact.py OUT_DIR/traveller.glb traveller.glb
  ```

## What they cover

`cape.glb`: a pinned row, tethers, a backstop, 30 tapered capsules, a settled state, 79 garment bones, and a binding of 317
render vertices that are all particles. `skirt_cape.glb` adds a skirt of 3393 render vertices (420 are particles, 2916
sit on a proxy triangle by barycentric coordinates and an offset, and the 57 of its waistband keep their body weights)
and the cape's `backstop.sim` rows. All carry the backstop's skin rows (`backstop.skin.*`) and the file's one skin surface (`surface`; the cape and the skirt read its first triangles, the cape of `skirt_cape.glb` reads more of it than the skirt). `traveller.glb` is the case the pick is for: the cape's surface includes the jacket's sleeves.
