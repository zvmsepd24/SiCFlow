"""Robustness of Fig. 2d and 4c (fiber scale): LB dimension of real windows of the training tiles (set A, replicate 0) by
area, and of held-out windows, for k = 5, 10, 20. Windows and subsets drawn as in scripts/evaluate_checkerboard.py."""
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_checkerboard import N_LB, N_WIN, real_windows  # noqa: E402
from genmicro import sic  # noqa: E402
from genmicro.checkerboard import COLS, LEVELS, K, T, chosen_tiles  # noqa: E402
from genmicro.descriptors import two_point  # noqa: E402
from genmicro.lid import levina_bickel  # noqa: E402
from genmicro.phases import phases  # noqa: E402

plane = sic.load_plane().cpu().numpy()


def tp(gray):
    fib = torch.as_tensor(np.stack([phases(g) for g in gray]) == 1).cuda()
    sx, sy, _ = two_point(fib, K // 2, periodic=False)
    return torch.cat([sx[:, 1:], sy[:, 1:]], 1).double().cpu().numpy()


def dims(d, seed):
    idx = np.random.default_rng(seed).choice(len(d), N_LB, replace=False)
    return [float(np.nanmean(levina_bickel(d[idx], k=k))) for k in (5, 10, 20)]


for rep in (0, 1, 2):
    for lev, n_pairs in enumerate(LEVELS):
        boxes = [((t // COLS) * T, (t % COLS) * T, T, T) for t in chosen_tiles(rep, lev)["A"]]
        v = dims(tp(real_windows(plane, boxes, N_WIN, 10 + lev)), 4)
        print(f"rep {rep} crops {n_pairs * 4:4d}  " + "  ".join(f"k={k}: {x:.2f}" for k, x in zip((5, 10, 20), v)), flush=True)
held = [(0, 2768, plane.shape[0], plane.shape[1] - 2768)]
v = dims(tp(real_windows(plane, held, N_WIN, 1)), 5)
print("held-out crops  481  " + "  ".join(f"k={k}: {x:.2f}" for k, x in zip((5, 10, 20), v)))
