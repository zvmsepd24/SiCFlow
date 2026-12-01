"""Fiber arrangement of the paired models: distance to neighboring fibers along the edges of the Delaunay graph.

For every window (64 x 64 px), fibers are segmented (genmicro.fibers.fiber_table) and the Delaunay triangulation of all
fiber centroids is built. Edges whose two fibers both lie at least MARGIN px from the window border are kept, and their
lengths (um) are pooled over the 1024 windows of an ensemble. Two ensembles are compared by the Wasserstein-1 distance
between their pooled edge lengths. Delaunay neighbors of fiber centres are a standard description of fiber arrangement
in composites (Pyrz 1994; Vaughan and McCarthy 2010).
Ensembles as in scripts/evaluate_checkerboard.py (same windows, same noise): models A and B, real windows of tiles A and
B, two held-out sets; and windows of section 99 (columns 1700-3469, as in scripts/evaluate_independent.py).
Usage: python scripts/evaluate_delaunay.py 0 1 2 -> results/sic/convergence/delaunay.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import Delaunay
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from genmicro import sic  # noqa: E402
from genmicro.checkerboard import COLS, LEVELS, MM2_PER_TILE, T, chosen_tiles, tile_box  # noqa: E402
from genmicro.fibers import fiber_table  # noqa: E402
from genmicro.scores import load_model  # noqa: E402
from scripts.evaluate_checkerboard import CK, K, N_WIN, UM, generate, real_windows  # noqa: E402

MARGIN = 10
OUT = ROOT / "results/sic/convergence/delaunay.json"


def edge_lengths(windows):
    out = []
    for img in windows:
        c = fiber_table(img)["centroid"]
        if len(c) < 4:
            continue
        try:
            tri = Delaunay(c)
        except Exception:  # degenerate (collinear) centroids
            continue
        e = np.concatenate([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [0, 2]]])
        e = np.unique(np.sort(e, 1), axis=0)
        inner = ((c[:, 0] >= MARGIN) & (c[:, 0] <= K - MARGIN) & (c[:, 1] >= MARGIN) & (c[:, 1] <= K - MARGIN))
        keep = inner[e[:, 0]] & inner[e[:, 1]]
        out.append(np.linalg.norm(c[e[keep, 0]] - c[e[keep, 1]], axis=1) * UM)
    return np.concatenate(out) if out else np.zeros(0)


def w1(a, b):
    return float(wasserstein_distance(a, b))


def main(reps):
    plane = sic.load_plane().cpu().numpy()
    s99 = sic.load_section(99).cpu().numpy()
    held_box = [(0, 2768, plane.shape[0], plane.shape[1] - 2768)]
    held1 = edge_lengths(real_windows(plane, held_box, N_WIN, 1))
    held2 = edge_lengths(real_windows(plane, held_box, N_WIN, 2))
    sec99 = edge_lengths(real_windows(s99, [(0, 1700, s99.shape[0], 3470 - 1700)], N_WIN, 21))
    res = dict(margin_px=MARGIN, floor=w1(held1, held2), s99_vs_held=w1(sec99, held1),
               median_um=dict(held=float(np.median(held1)), s99=float(np.median(sec99))),
               edges=dict(held=len(held1), s99=len(sec99)), reps={})
    if OUT.exists():  # keep the replicates evaluated before
        res["reps"] = json.loads(OUT.read_text())["reps"]
    print(json.dumps({k: v for k, v in res.items() if k != "reps"}), flush=True)
    for rep in reps:
        z = torch.randn(N_WIN, 1, K, K, device="cuda", generator=torch.Generator(device="cuda").manual_seed(9000 + rep))
        rows = []
        for lev, n in enumerate(LEVELS):
            tile_idx = chosen_tiles(rep, lev)
            boxes = {s: [tile_box(t, rep) for t in tile_idx[s]] for s in "AB"}
            real = {s: edge_lengths(real_windows(plane, boxes[s], N_WIN, 10 + lev + (s == "B"))) for s in "AB"}
            gen = {s: edge_lengths(generate(load_model(CK / f"rep{rep}_level{lev}_{s}.pt"), z)) for s in "AB"}
            tiles = np.concatenate([real["A"], real["B"]])
            row = dict(level=lev, area_mm2=n * MM2_PER_TILE, convergence=w1(gen["A"], gen["B"]),
                       real_convergence=w1(real["A"], real["B"]),
                       fidelity={s: w1(gen[s], held1) for s in "AB"}, real_fidelity=w1(tiles, held1),
                       median_um={s: float(np.median(gen[s])) for s in "AB"},
                       edges={s: len(gen[s]) for s in "AB"})
            rows.append(row)
            print(json.dumps(dict(rep=rep, level=lev, AB=round(row["convergence"], 3), tilesAB=round(row["real_convergence"], 3),
                                  gen_held=round(np.mean(list(row["fidelity"].values())), 3),
                                  tiles_held=round(row["real_fidelity"], 3), edges=row["edges"])), flush=True)
        res["reps"][str(rep)] = rows
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [0, 1, 2])
