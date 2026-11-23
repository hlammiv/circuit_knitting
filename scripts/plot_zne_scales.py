#!/usr/bin/env python3
"""Fig. 9 variant: the noise-amplified points behind the zero-noise extrapolation.

Two panels (without / with knitting).  At each time: readout-corrected <N_f> at noise
scale 1, 1.5, 2 (shapes o, ^, D; colour darkens with noise), a thin line through them
extended to zero noise, and the linearly extrapolated value (star).  Noiseless curves
as in Fig. 9.  Stars: least-squares line through scales 1, 1.5, 2 extrapolated to 0. Values and exact
(delta-method) shot errors from data/zne_L3_exact.json (zne_review/export_L3.py);
knitted errors for 4 x 16384 shots per term.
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

ROOT = Path(__file__).resolve().parents[1]
# Okabe-Ito hues: blue (#0072B2) without knitting, vermillion (#D55E00) with knitting.
# Each is lightened / darkened for noise x1 / x1.5 / x2; the zero-noise star uses the base hue.
SHADES = {"direct": ("#80B9D9", "#0072B2", "#003A5C"), "knitted": ("#EAAF80", "#D55E00", "#6E3000")}
ZNE = {"direct": "#0072B2", "knitted": "#D55E00"}
SAME_STEP_COLOR = "#009E73"                        # Okabe-Ito bluish green
MARKERS = ("o", "^", "D")
TITLES = {"direct": "(b) without knitting, noise-scaled", "knitted": "(c) with knitting, noise-scaled"}


def main():
    z = json.load(open(ROOT / "data/zne_scale_points.json"))
    L = json.load(open(ROOT / "data/zne_L3_exact.json"))
    t = np.array(z["t"]); scales = np.array(z["scales"])
    T = np.round(np.arange(9) * 0.2, 10)
    same = np.load(ROOT / "mass_scan_plot_data/ferm_num_m1p125_trot.npy")[:9]
    fine = load_data(DEFAULT_DATA, "line")["exact"]
    apply_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True)
    for ax, key in zip(axes, ("direct", "knitted")):
        y = np.array([e[key] for e in (L["scale1"], L["scale1.5"], L["scale2"])]).T
        s = np.array([e[key + "_err"] for e in (L["scale1"], L["scale1.5"], L["scale2"])]).T
        ax.plot(T, fine, color=BLACK, lw=1.4)
        ax.plot(T, same, ls="", marker="x", ms=6, mew=1.6, color=SAME_STEP_COLOR, zorder=5)
        y0, s0 = np.array(L["L3"][key]), np.array(L["L3"][key + "_err"])   # least-squares line through 1, 1.5, 2
        for i, ti in enumerate(t):                         # line from scale 2 down to scale 0
            xs = np.full(4, ti)                               # all at the same time
            ax.plot(xs, [y0[i], *y[i]], color="#999999", lw=0.6, alpha=0.6, zorder=2)
        for ci in range(3):
            ax.errorbar(t, y[:, ci], yerr=s[:, ci], fmt=MARKERS[ci], ms=4.2,
                        color=SHADES[key][ci], mec="white", mew=0.4, capsize=1.5, lw=0.8, zorder=3)
        ax.errorbar(t, y0, yerr=s0, fmt="*", ms=8, color=ZNE[key], mec=BLACK, mew=0.5,
                    capsize=2, lw=0.8, zorder=4)
        ax.errorbar([0], [same[0]], fmt="*", ms=8, color=ZNE[key], mec=BLACK, mew=0.5, zorder=4)
        finish_axes(ax, xlabel=r"$t$", ylabel=r"$\langle N_f\rangle$" if key == "direct" else "")
        add_trotter_regions(ax, left=-0.10)
        ax.set_ylim(0.215, 0.535)
        ax.set_title(TITLES[key], fontsize=10)
        ax.set_ylim(0.24, 0.52)
    handles = [Line2D([], [], color=BLACK, lw=1.4, label=r"noiseless, $\epsilon=0.05$"),
               Line2D([], [], ls="", marker="x", ms=6, mew=1.6, color=SAME_STEP_COLOR, label="noiseless, same Trotter steps")]
    for key, name in (("direct", "without"), ("knitted", "with")):
        handles += [Line2D([], [], ls="", marker=MARKERS[ci], ms=5, color=SHADES[key][ci], mec="white",
                           label=f"{name}, noise $\\times{scales[ci]:g}$") for ci in range(3)]
        handles.append(Line2D([], [], ls="", marker="*", ms=8, color=ZNE[key], mec=BLACK, mew=0.5,
                              label=f"{name}, zero noise"))
    fig.legend(handles=handles, ncol=5, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = ROOT / "paper/figures/fermion_number_zne_scales.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=170)
    print(out)


if __name__ == "__main__":
    main()
