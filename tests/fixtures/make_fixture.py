"""Writes the bevy_drape test fixtures with golem_mcp's own worker, forcing the cape, the skirt and the dress to be simulated.

Run from a golem_mcp checkout at the commit named in tests/fixtures/README.md:

    PYTHONPATH=src:blender/src:blender/_evaluate/dressing:tests .venv/bin/python make_fixture.py OUT_DIR

It dresses regular_male (a Quaternius body of the evaluator's fixtures, `tests/test_dressing.py::write_body_glb`
puts it in a GLB that is scaled by 0.55, turned 30 degrees about the vertical, Y up and moved) in each outfit
below with `simulate.SIMULATED` set before `dressing_worker.run`, as golem's PR E did for its end-to-end check.
"""
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
import simulate

simulate.SIMULATED = frozenset({"cape", "skirt", "dress"})
from golem_mcp import dressing_worker
from test_dressing import write_body_glb

glb = out / "body.glb"
fixture = write_body_glb(glb)
height = float(fixture["vertices"][:, 2].max())
OUTFITS = {"cape": ["cape"], "skirt_cape": ["skirt", "cape"], "traveller": ["top", "jacket", "cape"]}
for name, families in OUTFITS.items():
    layers = [{"family": f, "style": {}, "material": "cotton", "colour": None} for f in families]
    job = {"character": str(glb), "name": "body", "height_m": height, "out": str(out / f"{name}.glb"),
           "commit": "fixture", "outfit": layers, "palette": None, "seed": 0}
    report = dressing_worker.run(job)
    print(name, "faults:", report["faults"], "glb:", bool(report.get("glb")), flush=True)
