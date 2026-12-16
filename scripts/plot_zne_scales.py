#!/usr/bin/env python3
"""Fig. 9 variant: the noise-amplified points behind the zero-noise extrapolation.

Two panels (without / with knitting).  At each time: readout-corrected <N_f> at noise
scale 1, 1.5, 2 (shapes o, ^, D; colour darkens with noise), a thin line through them
extended to zero noise, and the linearly extrapolated value (star).  Noiseless curves
as in Fig. 9.  Stars: least-squares line through scales 1, 1.5, 2 extrapolated to 0. Values and exact
(delta-method) shot errors from data/zne_L3_exact.json (zne_review/export_L3.py);
knitted errors for 4 x 16384 shots per term.  Outer (faint, thick) bars add the
extrapolation-model spread (data/zne_systematics.json).  Dash-dotted: Eq. (trunc_fit) fitted to the
stars with the cosine-shape uncertainty SMOD added to every point.
Reads data/zne_scale_points.json, writes paper/figures/fermion_number_zne_scales.pdf.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_figure_style import BLACK, add_trotter_regions, apply_paper_style, finish_axes  # noqa: E402
from fit_fig7 import DEFAULT_DATA, load_data  # noqa: E402
from nf_convention import to_paper  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Okabe-Ito hues: blue (#0072B2) without knitting, vermillion (#D55E00) with knitting.
# Noise x1 uses the base hue and the Fig. 7 marker of each series; x1.5 and x2 darken it.
# The zero-noise star uses the base hue.
SHADES = {"direct": ("#0072B2", "#004C78", "#00283F"), "knitted": ("#D55E00", "#8F3F00", "#4F2300")}
SMOD = 0.0107   # rms miss of a single cosine on the noiseless same-step series
ZNE = {"direct": "#0072B2", "knitted": "#D55E00"}
SAME_STEP_COLOR = "#009E73"                        # Okabe-Ito bluish green
MARKERS = {"direct": ("o", "^", "D"), "knitted": ("s", "^", "D")}
TITLES = {"direct": "(a) without knitting", "knitted": "(b) with knitting"}


def main():
    z = json.load(open(ROOT / "data/zne_scale_points.json"))
    L = json.load(open(ROOT / "data/zne_L3_exact.json"))
    SY = json.load(open(ROOT / "data/zne_systematics.json"))
    t = np.array(z["t"]); scales = np.array(z["scales"])
    T = np.round(np.arange(9) * 0.2, 10)
    same = to_paper(np.load(ROOT / "mass_scan_plot_data/ferm_num_m1p125_trot.npy")[:9])
    fine = load_data(DEFAULT_DATA, "line")["exact"]
    apply_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True)
    for ax, key in zip(axes, ("direct", "knitted")):
        y = to_paper(np.array([e[key] for e in (L["scale1"], L["scale1.5"], L["scale2"])]).T)
        s = np.array([e[key + "_err"] for e in (L["scale1"], L["scale1.5"], L["scale2"])]).T
        ax.plot(T, fine, color=BLACK, lw=1.4)
        ax.plot(T, same, ls="", marker="x", ms=6, mew=1.6, color=SAME_STEP_COLOR, zorder=5)
        y0, s0 = to_paper(L["L3"][key]), np.array(L["L3"][key + "_err"])   # least-squares line through 1, 1.5, 2
        for i, ti in enumerate(t):                         # line from scale 2 down to scale 0
            xs = np.full(4, ti)                               # all at the same time
            ax.plot(xs, [y0[i], *y[i]], color="#999999", lw=0.6, alpha=0.6, zorder=2)
        for ci in range(3):
            ax.errorbar(t, y[:, ci], yerr=s[:, ci], fmt=MARKERS[key][ci], ms=4.2,
                        color=SHADES[key][ci], mec="white", mew=0.4, capsize=1.5, lw=0.8, zorder=3)
        tot = np.hypot(s0, np.array(SY[key]["sys_model"]))       # outer bar: shot + extrapolation model
        ax.errorbar(t, y0, yerr=tot, fmt="none", ecolor=ZNE[key], alpha=0.45, capsize=0, lw=2.2, zorder=3.5)
        ax.errorbar(t, y0, yerr=s0, fmt="*", ms=8, color=ZNE[key], mec=BLACK, mew=0.5,
                    capsize=2, lw=0.8, zorder=4)
        # plain cosine fit to the zero-noise points, with the cosine-shape uncertainty on every point
        ty = np.r_[0.0, t]; yy = np.r_[same[0], y0]; ss = np.sqrt(np.r_[1e-3, s0] ** 2 + np.r_[0, np.full(8, SMOD)] ** 2)
        cosf = lambda tt, A, C, D: A * np.cos(C * tt) + D
        p, _ = curve_fit(cosf, ty, yy, p0=[0.1, 2.3, 0.55], sigma=ss, absolute_sigma=True, maxfev=20000)
        rng = np.random.default_rng(5); dense = np.linspace(0, 1.6, 300); curves = []
        for _ in range(800):
            yb = yy + rng.normal(0, ss)
            try:
                curves.append(cosf(dense, *curve_fit(cosf, ty, yb, p0=p, sigma=ss, absolute_sigma=True, maxfev=20000)[0]))
            except RuntimeError:
                pass
        lo, hi = np.percentile(curves, [16, 84], axis=0)
        ax.fill_between(dense, lo, hi, color=ZNE[key], alpha=0.13, lw=0, zorder=1)
        ax.plot(dense, cosf(dense, *p), color=ZNE[key], lw=1.3, ls="-.", alpha=0.85, zorder=1)
        ax.text(0.97, 0.03, f"$C={p[1]:.2f}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5)
        ax.errorbar([0], [same[0]], fmt="*", ms=8, color=ZNE[key], mec=BLACK, mew=0.5, zorder=4)
        finish_axes(ax, xlabel=r"$t$", ylabel=r"$\langle N_f\rangle$" if key == "direct" else "")
        add_trotter_regions(ax, left=-0.10)
        ax.set_title(TITLES[key], fontsize=10)
        ax.set_ylim(0.48, 0.80)
    names = {"direct": "without", "knitted": "with"}
    # Rows: the curves; then each series from the largest noise down to zero noise.
    rows = [[Line2D([], [], color=BLACK, lw=1.4, label=r"noiseless, $\epsilon=0.05$"),
             Line2D([], [], ls="", marker="x", ms=6, mew=1.6, color=SAME_STEP_COLOR, label="noiseless, same Trotter steps")]
            + [Line2D([], [], color=ZNE[key], lw=1.3, ls="-.", label=f"{names[key]}, cosine fit") for key in names]]
    for key in names:
        rows.append([Line2D([], [], ls="", marker=MARKERS[key][ci], ms=5, color=SHADES[key][ci], mec="white",
                            label=f"{names[key]}, noise $\\times{scales[ci]:g}$") for ci in (2, 1, 0)]
                    + [Line2D([], [], ls="", marker="*", ms=8, color=ZNE[key], mec=BLACK, mew=0.5,
                              label=f"{names[key]}, zero noise")])
    handles = [row[col] for col in range(4) for row in rows]   # matplotlib fills legend columns first
    fig.legend(handles=handles, ncol=4, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = ROOT / "paper/figures/fermion_number_zne_scales.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=170)
    print(out)


if __name__ == "__main__":
    main()
