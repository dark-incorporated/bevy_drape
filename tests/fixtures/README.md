# Fixtures

Three dressed GLBs that `Ladvien/golem_mcp`'s own worker wrote with its `DARKINC_xpbd_cloth` writer, and the two scripts
that made them. Nothing here is hand-edited.

| File | Bytes | sha256 | Outfit | Cloths (particles, garment bones) |
|---|---|---|---|---|
| `cape.glb` | 737,372 | `bae27650407d506a61bcf46994de830beca8af26dfeb2cca771aa299cbf3855b` | cape | `garment_0_cape` (317, 79); the cloth skin has 101 joints |
| `skirt_cape.glb` | 1,418,560 | `67818a94a00e3f6907013a3ced0e3a86f77bb02ab689044be06f70c8ba7d197e` | skirt, then cape | `garment_0_skirt` (392, 112), `garment_1_cape` (204, 51); the cape's backstop reads 23 rows of the skirt; the cloth skin has 185 joints |
| `traveller.glb` | 1,816,516 | `9818ab507ca5838da352dbc66982d72af9e4b0e57346a6184d438eb6def7bd62` | top, jacket, cape | `garment_2_cape` (204, 51); the top and the jacket are skinned, so the cape's skin surface is the body, the top and the jacket; the cloth skin has 73 joints |

Most of each file is the skin surface (the body, and the skinned layers below a cloth, once) and one 181,178-byte PNG (the cotton base colour), which is how golem writes it.

## Provenance

- **Writer:** `Ladvien/golem_mcp` at `ac3d4ae` (branch `feat/cloth-spec-4`, issue #275): spec version 4.0. Each cloth
  carries its garment bones (`bones`: each bone's node, its particle, and a stencil of up to 24 particles with their
  offsets at the draft), and every simulated garment's mesh is skinned to one cloth skin: the body's 22 joints, then each
  cloth's `gb_` bones in layer order. The skin surface is held once (the root `surface` block, with `pickBand`) and each
  cloth names how many of its first triangles it reads (`backstop.skin.surfaceTriangles`). The reader refuses 3.0 and
  older by name (`spec_version_superseded`). If the merged writer differs from that commit, regenerate and replace the
  sha256 values above.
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
