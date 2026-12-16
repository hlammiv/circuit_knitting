#!/usr/bin/env python3
"""The zero-noise extrapolations themselves, at the two-Trotter-step times.

Rows: without / with knitting.  Columns: t = 1.0, 1.2, 1.4, 1.6.  Each panel plots the
readout-corrected, Gauss-law post-selected <N_f> against the noise scale (1, 1.5, 2), the
least-squares line through them extended to zero noise (star; inner bar exact delta-method shot error, outer faint bar adds the
extrapolation-model spread), and
the noiseless same-step value (green x, drawn slightly right of 0).  For the un-knitted
circuits the values measured at scales 0.25, 0.5, 0.75 are shown as open circles; they are
not used in the fit and test how well the line predicts lower noise.
Knitted errors for 4 x 16384 shots per term.
Reads data/zne_L3_exact.json, scripts/zne_review/lowscale_direct.json; writes paper/figures/zne_extrapolation.pdf.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_figure_style import BLACK, apply_paper_style  # noqa: E402
from plot_zne_scales import MARKERS, SAME_STEP_COLOR, SHADES, ZNE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ROWS = (("direct", "without knitting"), ("knitted", "with knitting"))
from nf_convention import to_paper  # noqa: E402


def main():
    z = json.load(open(ROOT / "data/zne_scale_points.json"))
    L = json.load(open(ROOT / "data/zne_L3_exact.json"))
    SY = json.load(open(ROOT / "data/zne_systematics.json"))
    low = json.load(open(ROOT / "scripts/zne_review/lowscale_direct.json"))      # un-knitted, scales 0.25-2
    t = np.array(z["t"]); x = np.array(z["scales"])
    same = to_paper(np.load(ROOT / "mass_scan_plot_data/ferm_num_m1p125_trot.npy")[1:9])
    cols = [i for i, ti in enumerate(t) if ti > 0.9]
    apply_paper_style()
    fig, axes = plt.subplots(2, len(cols), figsize=(7.2, 4.4), sharex=True, sharey="col")
    dense = np.linspace(0, 2.05, 100)
    for r, (key, name) in enumerate(ROWS):
        y = to_paper(np.array([e[key] for e in (L["scale1"], L["scale1.5"], L["scale2"])]).T)
        s = np.array([e[key + "_err"] for e in (L["scale1"], L["scale1.5"], L["scale2"])]).T
        yl, sl = to_paper(L["L3"][key]), np.array(L["L3"][key + "_err"])
        for c, i in enumerate(cols):
            ax = axes[r, c]
            b, a = np.polyfit(x, y[i], 1)
            ax.plot(dense, a + b * dense, color=ZNE[key], lw=1.1, zorder=2)
            if key == "direct":       # held out: measured at lower noise, not used in the fit
                lx = np.array(low["scales"][:3]); ly = to_paper(np.array(low["y"])[i, :3])
                ax.plot(lx, ly, "o", ms=4.5, mfc="white", mec=ZNE[key], mew=1.0, zorder=3)
            for ci in range(3):
                ax.errorbar(x[ci], y[i, ci], yerr=s[i, ci], fmt=MARKERS[key][ci], ms=5, color=SHADES[key][ci],
                            mec="white", mew=0.4, capsize=1.5, lw=0.8, zorder=3)
            ax.errorbar(0, yl[i], yerr=np.hypot(sl[i], SY[key]["sys_model"][i]), fmt="none", ecolor=ZNE[key],
                        alpha=0.45, capsize=0, lw=2.4, zorder=3.5)
            ax.errorbar(0, yl[i], yerr=sl[i], fmt="*", ms=10, color=ZNE[key], mec=BLACK, mew=0.5,
                        ecolor=ZNE[key], capsize=2, lw=1.0, zorder=4)
            ax.plot(0.06, same[i], "x", ms=7, mew=1.8, color=SAME_STEP_COLOR, zorder=5)
            ax.set_xlim(-0.12, 2.12); ax.set_xticks([0, 0.5, 1, 1.5, 2])
            ax.grid(alpha=0.25, lw=0.5)
            if r == 0:
                ax.set_title(f"$t={t[i]:.1f}$", fontsize=10)
            if r == 1:
                ax.set_xlabel("noise scale")
            if c == 0:
                ax.set_ylabel(f"{name}\n" + r"$\langle N_f\rangle$", fontsize=9)
    for c, i in enumerate(cols):            # make room above for the outer error bars
        high = max(to_paper(L["L3"][k])[i] + np.hypot(np.array(L["L3"][k + "_err"])[i], SY[k]["sys_model"][i]) for k in ("direct", "knitted"))
        lo, hi = axes[0, c].get_ylim(); axes[0, c].set_ylim(lo, max(hi, high + 0.004))
    handles = [Line2D([], [], color=BLACK, lw=1.1, label="least-squares line through scales 1, 1.5, 2"),
               Line2D([], [], ls="", marker="*", ms=9, color="#777777", mec=BLACK, mew=0.5, label="extrapolated to zero noise"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#777777", mew=1.0, label="scales 0.25, 0.5, 0.75 (not fitted)"),
               Line2D([], [], ls="", marker="x", ms=7, mew=1.8, color=SAME_STEP_COLOR, label="noiseless, same Trotter steps")]
    fig.legend(handles=handles, ncol=2, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = ROOT / "paper/figures/zne_extrapolation.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=170)
    print(out)


if __name__ == "__main__":
    main()
