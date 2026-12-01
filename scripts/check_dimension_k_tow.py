"""Robustness of Fig. 4c (tow scale): Levina-Bickel dimension of real layout windows by region width, for k = 5, 10, 20."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_tow_dimension import BAND, HELD, K, N, WIDTHS, describe, real_windows  # noqa: E402
from genmicro.lid import levina_bickel  # noqa: E402
from genmicro.twoscale import state_fields  # noqa: E402

plane = np.load(ROOT / "data/sic/section_plane.npy").astype(np.float32) / 127.5 - 1
frac = lambda c0, c1: ((state_fields(plane[:, c0:c1])[0][0].cpu().numpy()) + 1) / 2
band, held = frac(0, BAND), frac(HELD, plane.shape[1])
regions = {f"left {w}": band[:, :w] for w in WIDTHS}
regions["held-out band"] = held
for name, reg in regions.items():
    row = []
    for k in (5, 10, 20):
        v = [np.nanmean(levina_bickel(describe(real_windows(reg, N, np.random.default_rng(100 + r)))["two_point"], k=k))
             for r in range(5)]
        row.append(f"k={k}: {np.mean(v):.2f}")
    print(f"{name:14s} crops {reg.size / K ** 2:5.1f}  " + "  ".join(row), flush=True)
