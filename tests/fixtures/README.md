# Fixtures

Three dressed GLBs that `Ladvien/golem_mcp`'s own worker wrote with its `DARKINC_xpbd_cloth` writer, and the two scripts
that made them. Nothing here is hand-edited.

| File | Bytes | sha256 | Outfit | Cloths (particles, garment bones) |
|---|---|---|---|---|
| `cape.glb` | 737,372 | `2771cac3cd5cfd21dc19d2b3441ff3ba8bbec915948e5db44149cd77dcf73fe2` | cape | `garment_0_cape` (317, 79); the cloth skin has 101 joints |
| `skirt_cape.glb` | 1,418,560 | `413f4d33b4103dd571b5fa16a0a0b100413771e838b180b29948d8352f621f51` | skirt, then cape | `garment_0_skirt` (392, 112), `garment_1_cape` (204, 51); the cape's backstop reads 23 rows of the skirt; the cloth skin has 185 joints |
| `traveller.glb` | 1,816,516 | `f755b56c143d8c891d0bc3e60c279fb60e3077cb42dd3bb9d933e6dc793094f7` | top, jacket, cape | `garment_2_cape` (204, 51); the top and the jacket are skinned, so the cape's skin surface is the body, the top and the jacket; the cloth skin has 73 joints |

Most of each file is the skin surface (the body, and the skinned layers below a cloth, once) and one 181,178-byte PNG (the cotton base colour), which is how golem writes it.

## Provenance

- **Writer:** `Ladvien/golem_mcp` at `df9f1adb` (branch `feat/outer-ceiling`, issue #327): spec version 4.3, which adds
  the ceiling (`ceiling.*`: the free particles a later skinned layer covers, and that layer's surface wound inward). None
  of these outfits has a skinned layer over its cloth, so none carries a ceiling, and each file is byte for byte the
  4.1 file `b572b605` wrote but for its `specVersion` (the JSON's other values and the BIN chunk compared equal). No
  outfit golem ships gives `regular_male` a ceiling row at that commit (a belt over a dress, the townsfolk's dress, belt
  and scarf, the traveller with gloves, a skirt or a dress with boots, a cape with a scarf were drafted: none has one), so
  the tests that need a ceiling add one to `cape.glb` in memory (`tests/common/mod.rs`, `with_ceiling`). The cloth step
  was solved through `golem_drape` built against this crate's `feat/ceiling` branch (`a215d55`). Spec 4.1
  (`b572b605`, issue #321) stands a skin row's plane the standoff off a groove's walls, a wall's share of the offset
  fading from 75 to 90 degrees off the row's normal; the draft's standoffs and settled state are that rule's. Spec 4.0
  (`ac3d4ae`, issue #275) added the garment bones (`bones`: each bone's node, its particle, and a stencil of up to 24
  particles with their offsets at the draft), and every simulated garment's mesh is skinned to one cloth skin: the
  body's 22 joints, then each cloth's `gb_` bones in layer order. The skin surface is held once (the root `surface`
  block, with `pickBand`) and each cloth names how many of its first triangles it reads
  (`backstop.skin.surfaceTriangles`). The reader refuses 4.1 and older by name (`spec_version_superseded`). If the
  merged writer differs from that commit, regenerate and replace the sha256 values above.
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
- **Compaction:** `compact.py` (standard library only) turns each of those GLBs (1,102,096, 1,783,352 and 2,181,276 bytes) into the file
  here: it drops the body's mesh (the node, the skeleton and the skin stay), drops every accessor and buffer view nothing
  reaches, renumbers the rest (in the glTF and in the extension), and drops the empty `children` lists golem's test body
  writes. Every byte of the garments and of the extension's arrays is copied.

  ```sh
  python3 compact.py OUT_DIR/cape.glb cape.glb
  python3 compact.py OUT_DIR/skirt_cape.glb skirt_cape.glb
  python3 compact.py OUT_DIR/traveller.glb traveller.glb
  ```

## What they cover

`cape.glb`: a pinned row, tethers, a backstop, 28 capsules, a settled state, 79 garment bones, and a binding of 317
render vertices that are all particles. `skirt_cape.glb` adds a skirt of 3393 render vertices (420 are particles, 2916
sit on a proxy triangle by barycentric coordinates and an offset, and the 57 of its waistband keep their body weights)
and the cape's `backstop.sim` rows. All carry the backstop's skin rows (`backstop.skin.*`) and the file's one skin surface (`surface`; the cape and the skirt read its first triangles, the cape of `skirt_cape.glb` reads more of it than the skirt). `traveller.glb` is the case the pick is for: the cape's surface includes the jacket's sleeves.
