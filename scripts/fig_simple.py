"""Simple figures of the paper (one claim each) and Table 1.

Fig. 1 (fig1_test): the section with the training and held-out bands; the checkerboard of 128 px tiles (sets A and B);
       the tiles of set A and set B at the five training areas.
Fig. 2 (fig2_copying): generated windows and their closest training window at the smallest and largest area; fraction
       of generated windows closer to the training tiles than any held-out window; same-noise agreement of models A
       and B (dashed: two training seeds on identical data); Levina-Bickel dimension of the two-point curves of
       generated windows and of windows of the training tiles.
Fig. 3 (fig3_gap): FID between the paired models and from the models to held-out material against training area, with
       the same distances for real windows of the training tiles, two held-out sets and section 99. Panel a adds a
       theory line: a fall toward the floor (two held-out sets) in inverse proportion to the training area, the decay of
       a model's dependence on its training set once it stops memorizing (Pai et al. 2026), with one constant fitted to
       the two largest areas.
Fig. 4 (fig4_tow): fiber-fraction layout of the training band with its halves and a 0.53 mm window; copying against the
       number of training windows for the paired fiber-scale models and the layout models (0.13-0.53 mm windows); intrinsic
       dimension of real windows against the number of windows in the region they are cut from, at both scales; same-noise
       agreement and copying of the layout models of the two halves (and of the whole band) against training steps.
Supplementary Fig. S1 (figS1_families): the paired test for diffusion (DDPM), a VAE and Glow against flow matching
       (replicates 0-2, the grid the families were trained on): generated windows, copying, agreement, FID to held-out.
Supplementary Fig. S2 (figS2_model): FID to held-out at equal training (8000 steps from scratch) for the paired models
       (3.2 mm^2 each) and the 64-pixel model of the whole training band (6.8 mm^2); FID against sampler steps.
Table 1 (table1.tex): distances at the largest training area, with the Delaunay neighbor distance if computed for every
       replicate. Supplementary Table S1 (tableS1.tex): the range of the replicate-dependent columns over the replicates.
Data: results/sic/convergence/rep{R}.json for every complete replicate (0-2: grid at the corner of the band; 3-7: new
      pair orders and a shifted grid) and rep0_samples.npz (scripts/evaluate_checkerboard.py),
      results/sic/families/{ddpm,vae,glow}_rep*.json and *_rep0_samples.npz (scripts/evaluate_family.py),
      results/sic/convergence/delaunay.json (scripts/evaluate_delaunay.py),
      results/sic/windows (scripts/evaluate_windows.py, scripts/disagreement.py),
      results/sic/sections/independent_real.json (scripts/evaluate_independent.py --real),
      results/sic/towscale/real.json, agreement.json, layouts_*.json (scripts/evaluate_tow_scale.py),
      results/sic/towscale/dimension.json (scripts/evaluate_tow_dimension.py),
      results/sic/towscale/paired_seeds/ (two seeds of each half, evaluated together: scripts/evaluate_tow_scale.py
      layouts/{A,B}{500,1000,}_s{1,2} --out paired_seeds; falls back to one model of B if absent),
      results/sic/towscale/strips/summary.json (second split into interleaved strips; scripts/strips_summary.py).
Needs the GPU for Fig. 4a (genmicro.twoscale.state_fields).
Writes figures/simple/*.pdf, *.png and figures/simple/table1.tex.
"""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.figstyle import DOUBLE, GRID, INK, INK2, SERIES, image_axis, panel_label, plain_log_axis, plt  # noqa: E402
from genmicro.checkerboard import COLS, LEVELS, MM2_PER_TILE, ROWS, T, pair_order, pairs  # noqa: E402

OUT = ROOT / "figures/simple"
W_DIR = ROOT / "results/sic/windows"
BLUE, ORANGE = SERIES[0], SERIES[1]
FLOOR = "lightgray"
UM = 1.04
FIBERS_PER_MM2 = 16704 / 9.24
AREA_TICKS = [0.02, 0.1, 0.3, 1, 3]
BAND_MM2 = 2376 * 2640 * UM ** 2 / 1e6


def load_reps():
    """Every replicate evaluated with all five areas: 0-2 (grid at the corner of the band) and, when present, 3 on (new
    pair orders and a random shift of the grid; genmicro.checkerboard.grid_offset)."""
    import re
    files = sorted((p for p in (ROOT / "results/sic/convergence").glob("rep*.json") if re.fullmatch(r"rep\d+\.json", p.name)),
                   key=lambda p: int(p.stem[3:]))
    reps = [json.loads(p.read_text()) for p in files]
    return [r for r in reps if len(r) == len(LEVELS)]


def series(reps, f):
    v = np.array([[f(row) for row in rep] for rep in reps])
    return v.mean(0), v.min(0), v.max(0)


def plot_line(ax, x, reps, f, color, label, ls="-", marker="o"):
    m, lo, hi = series(reps, f)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(x, m, ls, color=color, marker=marker, ms=3, lw=1.3, label=label)
    return m


def area_axis(ax):
    ax.set_xscale("log")
    plain_log_axis(ax, "x", AREA_TICKS)
    ax.set_xlabel("training area per model (mm$^2$)")


def to8(x):
    return np.clip((x.astype(np.float32) + 1) * 127.5, 0, 255)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def fig1():
    plane = np.load(ROOT / "data/sic/section_plane.npy")
    Wf = DOUBLE
    fig = plt.figure(figsize=(Wf, 0.62 * Wf))
    a = fig.add_axes([0.0, 0.36, 0.64, 0.6])
    a.imshow(plane[::2, ::2], cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    s2 = lambda v: v / 2
    a.add_patch(Rectangle((0, 0), s2(COLS * T) - 1, s2(ROWS * T) - 1, fill=False, ec=BLUE, lw=1.5))
    a.add_patch(Rectangle((s2(2768), 0), s2(3597 - 2768) - 1, s2(plane.shape[0]) - 1, fill=False, ec=INK, lw=1.5))
    box = dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.9)
    a.text(12, 12, "training band", fontsize=7, va="top", bbox=box)
    a.text(s2(2768) + 12, 12, "held-out band", fontsize=7, va="top", bbox=box)
    zy, zx, zn = 8, 6, 4
    a.add_patch(Rectangle((s2(zx * T), s2(zy * T)), s2(zn * T), s2(zn * T), fill=False, ec="white", lw=1.4))
    L = s2(500 / UM)
    x0, y0 = s2(2768) + 20, s2(plane.shape[0]) - 16
    a.add_patch(Rectangle((x0 - 10, y0 - 50), L + 20, 60, fc="black", ec="none", alpha=0.6))
    a.plot([x0, x0 + L], [y0 - 6] * 2, color="white", lw=2)
    a.text(x0 + L / 2, y0 - 14, "0.5 mm", color="white", fontsize=6.5, ha="center", va="bottom")
    lab_box = dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.6)
    a.add_patch(Rectangle((s2(300), s2(1700)), s2(512), s2(512), fill=False, ec=SERIES[2], lw=1.5))
    a.text(s2(300), s2(1700) - 8, "0.53 mm window (tow scale)", color="white", fontsize=6.3, va="bottom", bbox=lab_box)
    image_axis(a)
    panel_label(a, "a", x=0.0, y=1.01)

    b = fig.add_axes([0.685, 0.42, 0.30, 0.30 / 0.62])  # square: height fraction = width fraction * W / H
    b.imshow(plane[zy * T:(zy + zn) * T, zx * T:(zx + zn) * T], cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    for di in range(zn):
        for dj in range(zn):
            is_a = (zy + di + zx + dj) % 2 == 0
            col = BLUE if is_a else ORANGE
            b.add_patch(Rectangle((dj * T + 2, di * T + 2), T - 4, T - 4, fill=False, ec=col, lw=1.5))
            b.text(dj * T + 8, di * T + 8, "A" if is_a else "B", fontsize=7, color="white", va="top", fontweight="bold",
                   bbox=dict(boxstyle="square,pad=0.1", fc=col, ec="none"))
    b.add_patch(Rectangle((T + 40, 2 * T + 30), 64, 64, fill=False, ec="white", lw=1.2, ls="--"))
    b.text(T + 40, 2 * T + 30 + 64 + 6, "64 px window\n(fiber scale)", color="white", fontsize=6, va="top",
           bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.6))
    image_axis(b)
    panel_label(b, "b", x=0.0, y=1.01)

    p = pairs()
    order = [tuple(divmod(t, COLS) for t in p[i]) for i in pair_order(0)]
    band = plane[:ROWS * T, :COLS * T]
    tw, gap = 0.185, 0.0175
    for lev, n in enumerate(LEVELS):
        c = fig.add_axes([0.01 + lev * (tw + gap), 0.02, tw, 0.27])
        c.imshow(band[::4, ::4], cmap="gray", vmin=0, vmax=255, interpolation="lanczos", alpha=0.5)
        for (ia, ja), (ib, jb) in order[:n]:
            c.add_patch(Rectangle((ja * T / 4, ia * T / 4), T / 4, T / 4, fc=BLUE, ec="none"))
            c.add_patch(Rectangle((jb * T / 4, ib * T / 4), T / 4, T / 4, fc=ORANGE, ec="none"))
        image_axis(c)
        for sp in c.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(INK2)
            sp.set_linewidth(0.5)
        c.set_title(f"{n * MM2_PER_TILE:.2g} mm$^2$", fontsize=7, pad=2)
        if lev == 0:
            panel_label(c, "c", x=0.0, y=1.12)
    save(fig, "fig1_test")


def fig2(reps):
    x = np.array([row["area_mm2"] for row in reps[0]])
    d = np.load(ROOT / "results/sic/convergence/rep0_samples.npz")
    dis = json.loads((W_DIR / "disagreement.json").read_text())
    Wf = DOUBLE
    Hf = 0.52 * Wf
    fig = plt.figure(figsize=(Wf, Hf))
    side = 0.105
    for b, lev in enumerate((0, 4)):
        gen, near, sim = d[f"genA{lev}"], d[f"nearA{lev}"], d[f"simA{lev}"]
        bx = 0.08 + b * 0.47
        fig.text(bx + side * 1.6, 0.965, f"{x[lev]:.2g} mm$^2$ per model", fontsize=7, ha="center", va="bottom", color=INK)
        for c, i in enumerate((1, 4, 7)):
            for k, img in enumerate((gen[i], near[i])):
                ax = fig.add_axes([bx + c * (side * 1.1), 0.735 - k * (side * Wf / Hf * 1.04), side, side * Wf / Hf])
                ax.imshow(to8(img), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                image_axis(ax)
                if k == 0:
                    ax.text(0.5, 1.02, f"NCC {sim[i]:.2f}", transform=ax.transAxes, fontsize=6, color=INK2, ha="center",
                            va="bottom")
                if c == 0 and b == 0:
                    ax.text(-0.08, 0.5, ("generated", "closest\ntraining\nwindow")[k], transform=ax.transAxes,
                            fontsize=6.5, color=INK2, ha="right", va="center")
                    if k == 0:
                        panel_label(ax, "a", x=-0.9, y=1.12)
    y0, h, w = 0.1, 0.33, 0.245
    axs = [fig.add_axes([x_, y0, w, h]) for x_ in (0.075, 0.415, 0.75)]
    copy = lambda r: np.mean([np.mean(np.array(r["copy"][s]["generated_all"]) > max(r["copy"][s]["held_out_all"]))
                              for s in "AB"])
    mc = plot_line(axs[0], x, reps, copy, INK, "generated windows")
    axs[0].set_ylim(-0.03, 1.03)
    axs[0].set_ylabel("fraction copied")
    axs[0].set_title("copying", fontsize=7, pad=3)
    ma = plot_line(axs[1], x, reps, lambda r: r["agreement"], ORANGE, "models A and B")
    seeds = float(np.mean(dis["single64_seed1,single64"]["agreement"]))
    axs[1].axhline(seeds, color=INK2, ls="--", lw=1.0)
    axs[1].text(0.02, seeds - 0.03, "two seeds, same data", fontsize=6, color=INK2, va="top")
    axs[1].set_ylim(-0.03, 1.03)
    axs[1].set_ylabel("same-noise correlation")
    axs[1].set_title("agreement of A and B", fontsize=7, pad=3)
    md = plot_line(axs[2], x, reps, lambda r: np.mean([r["dimension"]["generated"][s]["two_point"] for s in "AB"]),
                   BLUE, "generated windows")
    mt = plot_line(axs[2], x, reps, lambda r: np.mean([r["dimension"]["training"][s]["two_point"] for s in "AB"]),
                   INK2, "training tiles", ls="--", marker=None)
    held = float(series(reps, lambda r: r["dimension"]["held_out"]["two_point"])[0].mean())
    axs[2].axhline(held, color=INK2, ls=":", lw=1.0)
    axs[2].text(0.02, held + 0.12, "held-out windows", fontsize=6, color=INK2, va="bottom")
    axs[2].set_ylim(2, 7.6)
    axs[2].set_ylabel("intrinsic dimension")
    axs[2].set_title("variety of windows", fontsize=7, pad=3)
    axs[2].legend(fontsize=6, loc="lower right", handlelength=2.2)
    for ax, letter in zip(axs, "bcd"):
        area_axis(ax)
        panel_label(ax, letter, x=-0.3, y=1.04)
    save(fig, "fig2_copying")
    return dict(copy=mc, agreement=ma, seeds=seeds, dim=md, dim_tiles=mt, dim_held=held,
                fibers=x * FIBERS_PER_MM2)


def fig3(reps, s99):
    x = np.array([row["area_mm2"] for row in reps[0]])
    floor = reps[0][0]["floor"]["fid"]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.78, DOUBLE * 0.3), sharey=True)
    plt.subplots_adjust(wspace=0.12, left=0.09, right=0.99, bottom=0.2, top=0.88)
    lo, hi = 10, 200
    for ax in axs:
        ax.axhspan(lo, floor, color=FLOOR, lw=0, zorder=0)
    ax = axs[0]
    m_ab = plot_line(ax, x, reps, lambda r: r["convergence"]["fid"], ORANGE, "model A vs model B")
    plot_line(ax, x, reps, lambda r: r["real_convergence"]["fid"], INK2, "tiles A vs tiles B", ls="--", marker=None)
    # Theory line: once models stop memorizing, their dependence on their own training set falls toward a floor in
    # inverse proportion to the number of training examples (Pai et al. 2026). Floor: two held-out sets; one constant,
    # fitted in log to the two largest areas (copying below a tenth); drawn from 0.28 mm^2 on.
    c = float(np.exp(np.mean(np.log((m_ab[3:] - floor) * x[3:]))))
    xs = np.geomspace(x[2], x[-1], 60)
    ax.plot(xs, floor + c / xs, ":", color=INK, lw=1.1, label="decay as 1/N (theory)")
    ax.set_title("between the paired models", fontsize=7, pad=3)
    ax.set_ylabel("FID")
    ax = axs[1]
    plot_line(ax, x, reps, lambda r: np.mean([r["fidelity"][s]["fid"] for s in "AB"]), BLUE, "models vs held-out")
    plot_line(ax, x, reps, lambda r: r["real_fidelity"]["fid"], INK2, "tiles vs held-out", ls="--", marker=None)
    ax.axhline(s99["fid"], color=INK, ls="-.", lw=1.0, label="section 99 vs held-out")
    ax.set_title("to held-out material", fontsize=7, pad=3)
    for ax, letter in zip(axs, "ab"):
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        plain_log_axis(ax, "y", [10, 20, 50, 100, 200])
        area_axis(ax)
        ax.legend(loc="upper right", fontsize=6, handlelength=2.2)
        ax.text(0.02, 0.03, "two held-out sets", transform=ax.transAxes, fontsize=6, color=INK2, va="bottom")
        panel_label(ax, letter, x=-0.12 if letter == "b" else -0.2, y=1.04)
    save(fig, "fig3_gap")
    return dict(c=c, floor=floor, theory=floor + c / x[2:], observed=m_ab[2:])


def ev(tag):
    f = W_DIR / f"eval_{tag}.json"
    return json.loads(f.read_text())["fidelity"] if f.exists() else None


def values(names):
    return [ev(n + s)["fid"] for n in names for s in ("", "@32n1", "@32n2") if ev(n + s)]


def fig4():
    ref = json.loads((W_DIR / "references.json").read_text())
    paired = values(["A4scratch", "B4scratch"])
    whole = values(["single64", "single64_seed1"])
    steps = [8, 16, 32, 64, 128]
    fid_steps = [ev("single64" if s == 32 else f"single64@{s}")["fid"] for s in steps]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.7, DOUBLE * 0.3), sharey=True,
                            gridspec_kw=dict(width_ratios=[0.8, 1.2]))
    plt.subplots_adjust(wspace=0.15, left=0.1, right=0.99, bottom=0.2, top=0.88)
    for ax in axs:
        ax.axhspan(0, ref["floor"]["fid"], color=FLOOR, lw=0, zorder=0)
        ax.axhline(ref["training_band"]["fid"], color=INK2, ls="--", lw=1.0, zorder=1)
    ax = axs[0]
    for i, (v, col) in enumerate(((paired, BLUE), (whole, ORANGE))):
        ax.bar(i, np.mean(v), width=0.6, color=col, alpha=0.85, lw=0, zorder=2)
        ax.plot(i + np.linspace(-0.13, 0.13, len(v)), v, "o", color="white", mec=INK, ms=3.2, mew=0.7, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"paired models\n{MM2_PER_TILE * LEVELS[-1]:.1f} mm$^2$ each", f"one model\n{BAND_MM2:.1f} mm$^2$"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("FID to held-out")
    ax.set_title("twice the data", fontsize=7, pad=3)
    ax = axs[1]
    ax.plot(steps, fid_steps, "o-", color=ORANGE, ms=3.5, lw=1.3)
    ax.plot([32], [fid_steps[2]], "o", ms=7, mfc="none", mec=INK, mew=0.9)
    ax.text(32 * 1.12, fid_steps[2] + 2, "used in this work", fontsize=6, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(steps)
    ax.set_xticklabels([str(s) for s in steps])
    ax.minorticks_off()
    ax.set_xlabel("sampler steps (one model, 6.8 mm$^2$)")
    ax.set_title("sampler", fontsize=7, pad=3)
    ax.set_ylim(0, 65)
    ax.text(140, ref["training_band"]["fid"] + 1, "real windows of the training band", fontsize=6, color=INK2,
            ha="right", va="bottom")
    for ax, letter in zip(axs, "ab"):
        panel_label(ax, letter, x=-0.25 if letter == "a" else -0.1, y=1.04)
    save(fig, "figS2_model")
    return dict(paired=paired, whole=whole, steps=dict(zip(steps, fid_steps)), band=ref["training_band"]["fid"],
                floor=ref["floor"]["fid"], wide=values(["single64_wide"]), longer=values(["single64_steps12000"]))


def fig5(reps):
    """Tow scale: copying against training windows at both scales; the paired test of layout models of two halves."""
    from scripts.fig_tow_copying import LAYOUTS
    from scripts.fig_tow_paired import FULL, NAMES, STEPS, above, frac, key, lname, load
    from genmicro.twoscale import state_fields
    ts = ROOT / "results/sic/towscale"
    real = json.loads((ts / "real.json").read_text())
    agree = json.loads((ts / "agreement.json").read_text())
    dis = json.loads((W_DIR / "disagreement.json").read_text())
    plane = np.load(ROOT / "data/sic/section_plane.npy").astype(np.float32) / 127.5 - 1
    band = frac(state_fields(plane[:, :2640])[0, 0].cpu().numpy())
    GREEN = SERIES[2]
    Wf, Hf = DOUBLE, 0.64 * DOUBLE
    fig = plt.figure(figsize=(Wf, Hf))
    # a: fiber-fraction layout of the training band, its halves and one 0.53 mm crop
    a = fig.add_axes([0.0, 0.55, 0.27, 0.38])
    a.imshow(band, cmap="Greys_r", vmin=0, vmax=0.65)
    a.axvline(165, color=ORANGE, lw=1.3)
    for x, t in ((82, "A"), (247, "B")):
        a.text(x, -6, t, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=INK)
    a.add_patch(Rectangle((20, 200), 64, 64, fill=False, ec=GREEN, lw=1.5))
    image_axis(a)
    a.set_title("fiber fraction of the training band", fontsize=7, pad=12)
    panel_label(a, "a", x=-0.02, y=1.12)
    px = 1.04e-3
    n_fib_band, n_tow_band = 2376 * 2640 / 64 ** 2, 297 * 330 / 64 ** 2
    top = lambda ax: ax.get_xaxis_transform()

    def crops_axis(ax, xlabel):
        ax.set_xscale("log")
        plain_log_axis(ax, "x", [3, 10, 30, 100, 300, 1000])
        ax.set_xlim(2.5, 3000)
        ax.set_xlabel(xlabel)
        for n, col, txt in ((n_tow_band, GREEN, f"{n_tow_band:.0f}"), (n_fib_band, BLUE, f"{n_fib_band:.0f}")):
            ax.axvline(n, color=col, ls="--", lw=0.8, zorder=0)
            ax.text(n, 1.01, txt, transform=top(ax), color=col, fontsize=5.8, ha="center", va="bottom")

    # b: copying against crops in the training data, both scales
    b = fig.add_axes([0.355, 0.58, 0.27, 0.33])
    fib = np.array([[np.mean([np.mean(np.array(e["copy"][s]["generated_all"]) > max(e["copy"][s]["held_out_all"]))
                              for s in "AB"]) for e in rep] for rep in reps])
    nfib = np.array([e["area_mm2"] / (64 * px) ** 2 for e in reps[0]])
    b.fill_between(nfib, fib.min(0), fib.max(0), color=BLUE, alpha=0.18, lw=0)
    b.plot(nfib, fib.mean(0), "o-", color=BLUE, ms=3.2, lw=1.3)
    lay = []
    for name, crop, cols in LAYOUTS:
        d = load(name)
        if d is None:
            continue
        held = np.array(real["copy_held"][f"{d['cols'][0]}:{d['cols'][1]} {crop}"])
        lay.append((297 * (cols // 8) / crop ** 2, float(np.mean(np.array(d["copy"][str(crop)]) > held.max())), crop))
    lay = np.array(lay)
    b.scatter(lay[:, 0], lay[:, 1], color=GREEN, marker="s", s=16, edgecolor="white", lw=0.4, zorder=3)
    b.text(2.8, 0.86, "fiber scale", color=BLUE, fontsize=6, va="top")
    b.text(2.8, 0.3, "tow scale", color=GREEN, fontsize=6, va="top")
    crops_axis(b, "windows in the training data")
    b.set_ylim(-0.03, 1.03)
    b.set_ylabel("fraction copied")
    b.set_title("copying", fontsize=7, pad=11)
    panel_label(b, "b", x=-0.3, y=1.1)
    # c: intrinsic dimension of real windows against crops in the region they are cut from, both scales
    cc = fig.add_axes([0.725, 0.58, 0.27, 0.33])
    dim = json.loads((ts / "dimension.json").read_text())["real"]
    m, lo, hi = series(reps, lambda r: np.mean([r["dimension"]["training"][s]["two_point"] for s in "AB"]))
    cc.fill_between(nfib, lo, hi, color=BLUE, alpha=0.18, lw=0)
    cc.plot(nfib, m, "o-", color=BLUE, ms=3.2, lw=1.3)
    held_fib = float(series(reps, lambda r: r["dimension"]["held_out"]["two_point"])[0].mean())
    n_fib_held = 2376 * (3597 - 2768) / 64 ** 2
    cc.plot([n_fib_held], [held_fib], "o", color=BLUE, mfc="white", ms=4, mew=1.0, zorder=3)
    tow = sorted((v["crops"], v["two_point"]["mean"], v["two_point"]["sd"]) for k, v in dim.items()
                 if k.startswith("left ") and k != "left half")
    tc, tm, tsd = np.array(tow).T
    cc.errorbar(tc, tm, yerr=tsd, fmt="s-", color=GREEN, ms=3, lw=1.3, capsize=0)
    hb = dim["held-out band"]
    cc.plot([hb["crops"]], [hb["two_point"]["mean"]], "s", color=GREEN, mfc="white", ms=4, mew=1.0, zorder=3)
    cc.text(2.8, 6.9, "fiber scale", color=BLUE, fontsize=6, va="top")
    cc.text(2.8, 0.75, "tow scale", color=GREEN, fontsize=6, va="top")
    cc.text(n_fib_held, held_fib - 0.45, "held-out", color=INK2, fontsize=5.8, ha="center", va="top")
    cc.text(hb["crops"] * 1.15, hb["two_point"]["mean"] - 0.75, "held-out", color=INK2, fontsize=5.8, ha="left", va="top")
    crops_axis(cc, "windows in the region")
    cc.set_ylim(0, 7.5)
    cc.set_ylabel("intrinsic dimension")
    cc.set_title("variety of real windows", fontsize=7, pad=11)
    panel_label(cc, "c", x=-0.3, y=1.1)
    # d: same-noise agreement of the layout models against training steps
    c = fig.add_axes([0.08, 0.1, 0.36, 0.3])
    # two seeds per half when evaluated together (scripts/evaluate_tow_scale.py ... --out paired_seeds)
    PS = ts / "paired_seeds"
    SEEDS = {500: ("A500", "B500"), 1000: ("A1000", "B1000"), 6000: ("A", "B")}
    two_seeds = (PS / "agreement.json").exists() and all(
        (PS / f"layouts_{h}_s{k}.json").exists() for s in STEPS for h in SEEDS[s] for k in (1, 2))
    if two_seeds:
        ag = json.loads((PS / "agreement.json").read_text())
        pair = lambda x, y: ag.get(f"layouts/{x} | layouts/{y}", ag.get(f"layouts/{y} | layouts/{x}"))
        same_all = [[pair(f"{h}_s1", f"{h}_s2") for h in SEEDS[s]] for s in STEPS]
        cross_all = [[pair(f"{SEEDS[s][0]}_s{i}", f"{SEEDS[s][1]}_s{j}") for i in (1, 2) for j in (1, 2)] for s in STEPS]

        def copied(n):
            d = json.loads((PS / f"layouts_{n}.json").read_text())
            h = np.array(real["copy_held"][f"{d['cols'][0]}:{d['cols'][1]} 64"])
            return float(np.mean(np.array(d["copy"]["64"]) > h.max()))

        halves_all = [[copied(f"{h}_s{k}") for h in SEEDS[s] for k in (1, 2)] for s in STEPS]
        same_lab, cross_lab = "same half, two seeds", "half A vs half B"
        # b: the second seed of half B at 6000 steps, so that b shows the same four models of the halves as e
        b.scatter([297 * 165 / 64 ** 2], [copied("B_s2")], color=GREEN, marker="s", s=16, edgecolor="white", lw=0.4,
                  zorder=3)
    else:
        same_all = [[agree[f"{key(NAMES[s][0])} | {key(NAMES[s][1])}"]] for s in STEPS]
        cross_all = [[agree[f"{key(NAMES[s][0])} | {key(NAMES[s][2])}"], agree[f"{key(NAMES[s][1])} | {key(NAMES[s][2])}"]]
                     for s in STEPS]
        halves_all = [[above(n, real) for n in NAMES[s]] for s in STEPS]
        same_lab, cross_lab = "A vs A, other seed", "A vs B"

    def spread(ax, v, fmt, col, lab):
        v = [np.array(x, float) for x in v]
        mean = [x.mean() for x in v]
        ax.fill_between(STEPS, [x.min() for x in v], [x.max() for x in v], color=col, alpha=0.18, lw=0)
        ax.plot(STEPS, mean, fmt, color=col, ms=3.2, lw=1.3, label=lab)
        return mean

    same = spread(c, same_all, "o-", INK2, same_lab)
    cross = spread(c, cross_all, "s-", ORANGE, cross_lab)
    # second split: interleaved strips (scripts/strips_summary.py)
    sp = ts / "strips/summary.json"
    strips = json.loads(sp.read_text()) if sp.exists() else None
    if strips:
        st = sorted(int(s) for s in strips)
        c.plot(st, [strips[str(s)]["cross"] for s in st], "s--", color=ORANGE, mfc="white", ms=3.4, lw=1.0,
               label="interleaved strips, A vs B")
    fib_seeds = float(np.mean(dis["single64_seed1,single64"]["agreement"]))
    fib_pair = float(np.mean([rep[-1]["agreement"] for rep in reps]))
    c.axhline(fib_pair, color=BLUE, ls=":", lw=1.0)
    c.text(7000, fib_pair + 0.02, "fiber scale, A vs B", color=BLUE, fontsize=5.8, ha="right", va="bottom")
    c.set_ylim(0, 1)
    c.set_ylabel("same-noise correlation")
    c.set_title("agreement of layout models", fontsize=7, pad=3)
    c.legend(fontsize=5.8, loc="lower left", handlelength=1.8)
    # e: copying of the layout models against training steps
    dd = fig.add_axes([0.6, 0.1, 0.36, 0.3])
    halves = spread(dd, halves_all, "s-", ORANGE, "halves A and B (12 windows)")
    if strips:
        dd.plot(st, [np.mean(list(strips[str(s)]["copied"].values())) for s in st], "s--", color=ORANGE, mfc="white",
                ms=3.4, lw=1.0, label="interleaved strips (12 windows)")
    fsteps = [s for s in FULL if all(load(lname(n)) for n in FULL[s])]
    full_all = [np.array([above(n, real) for n in FULL[s]]) for s in fsteps]
    full = [x.mean() for x in full_all]
    dd.fill_between(fsteps, [x.min() for x in full_all], [x.max() for x in full_all], color=INK, alpha=0.12, lw=0)
    dd.plot(fsteps, full, "o-", color=INK, ms=3.2, lw=1.3, label="whole band (24 windows)")
    dd.set_ylim(0, 0.7)
    dd.set_ylabel("fraction copied")
    dd.set_title("copying of layout models", fontsize=7, pad=3)
    dd.legend(fontsize=5.8, loc="upper left", handlelength=1.8)
    for ax, letter in ((c, "d"), (dd, "e")):
        ax.set_xscale("log")
        ax.set_xticks([500, 1000, 2000, 6000], ["500", "1000", "2000", "6000"])
        ax.minorticks_off()
        ax.set_xlim(400, 7500)
        ax.set_xlabel("training steps")
        panel_label(ax, letter, x=-0.2, y=1.04)
    save(fig, "fig4_tow")
    return dict(fib=np.round(fib.mean(0), 3).tolist(), nfib=nfib.round(1).tolist(),
                layouts=[(round(n, 1), round(v, 3), int(cr)) for n, v, cr in lay], two_seeds=two_seeds,
                same=np.round(same, 3).tolist(), same_all=np.round(np.array(same_all, float), 3).tolist(),
                cross=np.round(cross, 3).tolist(), cross_all=np.round(np.array(cross_all, float), 3).tolist(),
                fib_pair=round(fib_pair, 3), fib_seeds=round(fib_seeds, 3),
                halves=np.round(halves, 3).tolist(), halves_all=np.round(np.array(halves_all, float), 3).tolist(),
                full=dict(zip(fsteps, np.round(full, 3).tolist())),
                full_all={s: np.round(x, 3).tolist() for s, x in zip(fsteps, full_all)},
                n_band=(round(n_fib_band), round(n_tow_band, 1)), dim_tiles=np.round(m, 2).tolist(),
                dim_held_fib=(round(n_fib_held), round(held_fib, 2)), dim_tow=list(zip(tc.round(1), tm.round(2))),
                dim_tow_held=(hb["crops"], round(hb["two_point"]["mean"], 2)))


def figS1(reps):
    """Other model families on the same checkerboard (replicates 0-2 of the flow models, the grid the families used)."""
    fam_dir = ROOT / "results/sic/families"
    style = {"flow matching": (INK, "o"), "diffusion (DDPM)": (SERIES[0], "s"), "VAE": (SERIES[1], "^"),
             "Glow": (SERIES[2], "D")}
    keys = {"diffusion (DDPM)": "ddpm", "VAE": "vae", "Glow": "glow"}
    fams = {"flow matching": [r for r in reps if r[0]["replicate"] < 3]}
    for lab, k in keys.items():
        fams[lab] = [json.loads(p.read_text()) for p in sorted(fam_dir.glob(f"{k}_rep[0-9].json"))]

    def copied(c):
        if "held_out_all" not in c:
            return c["above_held"]
        return float(np.mean(np.array(c["generated_all"]) > max(c["held_out_all"])))

    Wf, Hf = DOUBLE, 0.36 * DOUBLE
    fig = plt.figure(figsize=(Wf, Hf))
    # a: four windows of model A on the largest area, one row per family
    side, n_show = 0.12, 4
    fm = np.load(ROOT / "results/sic/convergence/rep0_samples.npz")
    for r, lab in enumerate(style):
        wins = fm["genA4"] if lab == "flow matching" else np.load(fam_dir / f"{keys[lab]}_rep0_samples.npz")["A4"]
        for c in range(n_show):
            ax = fig.add_axes([0.105 + c * side * Hf / Wf * 1.06, 0.83 - (r + 1) * side * 1.06 + 0.06, side * Hf / Wf, side])
            ax.imshow(to8(wins[c].astype(np.float32)), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            image_axis(ax)
            if c == 0:
                ax.text(-0.08, 0.5, lab.replace(" (", "\n("), transform=ax.transAxes, fontsize=6, color=style[lab][0],
                        ha="right", va="center")
                if r == 0:
                    panel_label(ax, "a", x=-1.6, y=1.08)
    fig.text(0.105, 0.93, "model A, 3.2 mm$^2$", fontsize=6.5, color=INK2, va="bottom")
    # b-d: copying, agreement, FID to held-out against training area
    axs = [fig.add_axes([x_, 0.17, 0.18, 0.68]) for x_ in (0.375, 0.6, 0.815)]

    def line(ax, lab, f):
        col, mk = style[lab]
        rr = fams[lab]
        x = [row["area_mm2"] for row in rr[0]]
        v = np.array([[f(row) for row in rep] for rep in rr])
        if len(rr) > 1:
            ax.fill_between(x, v.min(0), v.max(0), color=col, alpha=0.15, lw=0)
        ax.plot(x, v.mean(0), "-", marker=mk, color=col, ms=3, lw=1.2, label=lab)

    for lab in style:
        line(axs[0], lab, lambda row: np.mean([copied(row["copy"][s]) for s in "AB"]))
        line(axs[1], lab, lambda row: row["agreement"])
        line(axs[2], lab, lambda row: np.mean([row["fidelity"][s]["fid"] for s in "AB"]))
    axs[0].set_ylim(-0.03, 1.03)
    axs[0].set_ylabel("fraction copied")
    axs[0].set_title("copying", fontsize=7, pad=3)
    axs[1].set_ylim(-0.15, 1.0)
    axs[1].axhline(0, color=GRID, lw=0.6, zorder=0)
    axs[1].set_ylabel("same-noise correlation")
    axs[1].set_title("agreement", fontsize=7, pad=3)
    axs[1].legend(fontsize=5.6, loc="upper left", handlelength=1.6)
    axs[2].set_yscale("log")
    axs[2].set_ylim(20, 700)
    plain_log_axis(axs[2], "y", [20, 50, 100, 200, 500])
    tiles = np.mean([[row["real_fidelity"]["fid"] for row in rep] for rep in fams["flow matching"]], 0)
    axs[2].plot([row["area_mm2"] for row in fams["flow matching"][0]], tiles, "--", color=INK2, lw=1.0)
    axs[2].text(0.02, 0.03, "training tiles", transform=axs[2].transAxes, fontsize=6, color=INK2, va="bottom")
    axs[2].set_ylabel("FID to held-out")
    axs[2].set_title("fidelity", fontsize=7, pad=3)
    for ax, letter in zip(axs, "bcd"):
        area_axis(ax)
        panel_label(ax, letter, x=-0.36, y=1.04)
    save(fig, "figS1_families")
    return {lab: len(rr) for lab, rr in fams.items()}


def table1(reps, s99):
    keys = [("fid", "FID", "{:.0f}", 1), ("two_point", r"two-point function ($\times 10^{3}$)", "{:.1f}", 1e3),
            ("chords", r"chord lengths ($\times 10^{3}$)", "{:.1f}", 1e3), ("diameter", r"fiber diameter (\textmu m)", "{:.2f}", 1)]
    last = lambda f: np.array([f(rep[-1]) for rep in reps])
    rows, ranges = [], []
    for k, name, fmt, s in keys:
        cols = [last(lambda r: r["convergence"][k]), last(lambda r: r["real_convergence"][k]),
                last(lambda r: np.mean([r["fidelity"][a][k] for a in "AB"])), last(lambda r: r["real_fidelity"][k])]
        cells = [fmt.format(c.mean() * s) for c in cols]
        cells += [fmt.format(s99[k] * s), fmt.format(reps[0][-1]["floor"][k] * s)]
        rows.append(name + " & " + " & ".join(cells) + r" \\")
        ranges.append(name + " & " + " & ".join(f"{fmt.format(c.min() * s)}--{fmt.format(c.max() * s)}" for c in cols) + r" \\")
    dl = ROOT / "results/sic/convergence/delaunay.json"  # scripts/evaluate_delaunay.py
    if dl.exists():
        d = json.loads(dl.read_text())
        ids = {rep[0]["replicate"] for rep in reps}
        lr = [rows_[-1] for k, rows_ in d["reps"].items() if int(k) in ids]
        if len(lr) == len(reps):
            per = [np.array([r["convergence"] for r in lr]), np.array([r["real_convergence"] for r in lr]),
                   np.array([np.mean(list(r["fidelity"].values())) for r in lr]), np.array([r["real_fidelity"] for r in lr])]
            cols = [c.mean() for c in per] + [d["s99_vs_held"], d["floor"]]
            rows.append(r"Delaunay neighbor distance (\textmu m) & " + " & ".join(f"{c:.2f}" for c in cols) + r" \\")
            ranges.append(r"Delaunay neighbor distance (\textmu m) & " + " & ".join(f"{c.min():.2f}--{c.max():.2f}" for c in per) + r" \\")
    # Supplementary Table S1: range over the replicates of the four columns that depend on them
    (OUT / "tableS1.tex").write_text("\n".join([
        r"\begin{tabular}{lcccc}", r"\toprule",
        r" & \multicolumn{2}{c}{between the pairs} & \multicolumn{2}{c}{to held-out} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"descriptor & models & tiles & models & tiles \\", r"\midrule",
        *ranges, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    tex ="\n".join([r"\begin{tabular}{lcccccc}", r"\toprule",
                     r" & \multicolumn{2}{c}{between the pairs} & \multicolumn{2}{c}{to held-out} & & \\",
                     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                     r"descriptor & models & tiles & models & tiles & section 99 & two held-out sets \\", r"\midrule",
                     *rows, r"\bottomrule", r"\end{tabular}"])
    (OUT / "table1.tex").write_text(tex + "\n", encoding="utf-8")
    return tex


def main():
    reps = load_reps()
    s99 = json.loads((ROOT / "results/sic/sections/independent_real.json").read_text())["held_vs_s99"]
    fig1()
    k2 = fig2(reps)
    k3 = fig3(reps, s99)
    k4 = fig4()
    k5 = fig5(reps)
    print("fig4 (tow)", json.dumps(k5))
    print("figS1 replicates", figS1(reps))
    print("replicates", [rep[0]["replicate"] for rep in reps])
    tex = table1(reps, s99)
    x = np.array([row["area_mm2"] for row in reps[0]])
    show = lambda f: np.round(series(reps, f)[0], 3).tolist()
    print("area", np.round(x, 3).tolist(), "fibers", np.round(k2["fibers"], -1).tolist())
    print("copy", np.round(k2["copy"], 3).tolist(), "agree", np.round(k2["agreement"], 3).tolist(), "seeds", round(k2["seeds"], 3))
    print("dim", np.round(k2["dim"], 2).tolist(), "held", round(k2["dim_held"], 2))
    print("fid A-B", show(lambda r: r["convergence"]["fid"]), "tiles A-B", show(lambda r: r["real_convergence"]["fid"]))
    print("fid A-B theory (floor + c/A, from 0.28 mm2)", round(k3["c"], 2), np.round(k3["theory"], 1).tolist(),
          "observed", np.round(k3["observed"], 1).tolist())
    print("fid gen", show(lambda r: np.mean([r["fidelity"][s]["fid"] for s in "AB"])),
          "tiles", show(lambda r: r["real_fidelity"]["fid"]), "s99", round(s99["fid"], 1))
    print("paired scratch", np.round(k4["paired"], 1).tolist(), round(np.mean(k4["paired"]), 1))
    print("whole band", np.round(k4["whole"], 1).tolist(), round(np.mean(k4["whole"]), 1))
    print("steps", {k: round(v, 1) for k, v in k4["steps"].items()}, "band", round(k4["band"], 1), "floor", round(k4["floor"], 1))
    print("wide", np.round(k4["wide"], 1).tolist(), "longer", np.round(k4["longer"], 1).tolist())
    print(tex)


if __name__ == "__main__":
    main()
