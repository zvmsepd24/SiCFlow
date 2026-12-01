"""Second split at the tow scale: layout models trained on interleaved strips of the training band (set A: strips 1
and 3, set B: strips 2 and 4, each 660 px = 0.69 mm wide; 12 crops of 0.53 mm per set, as for the halves).
Prints the same-noise agreement (A vs B, and two seeds of A) and the fraction copied (generated windows closer to any
training strip of the model than any held-out window) after 500 and 6000 steps.
Data: results/sic/towscale/strips/ (scripts/evaluate_tow_scale.py layouts/strip... --out strips);
models from scripts/train_layout.py stripA500_s1 --cols 0:660 --extra 10:1320:1980 --steps 500 --seed 1, etc.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/sic/towscale/strips"


def copied(name):
    d = json.loads((D / f"layouts_{name}.json").read_text())
    return float(np.mean(np.array(d["copy_union"]["64"]) > max(d["held_union"]["64"])))


def main():
    ag = json.loads((D / "agreement.json").read_text())
    pair = lambda x, y: ag.get(f"layouts/{x} | layouts/{y}", ag.get(f"layouts/{y} | layouts/{x}"))
    out = {}
    for steps, (a, b) in ((500, ("stripA500", "stripB500")), (6000, ("stripA", "stripB"))):
        row = dict(cross=pair(f"{a}_s1", f"{b}_s1"), seeds=pair(f"{a}_s1", f"{a}_s2"),
                   copied={n: copied(n) for n in (f"{a}_s1", f"{a}_s2", f"{b}_s1") if (D / f"layouts_{n}.json").exists()})
        out[steps] = row
        print(steps, json.dumps(row))
    (D / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
