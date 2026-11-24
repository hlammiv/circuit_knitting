"""Step-size (BCH) extrapolation of the oscillation frequency from the 9-point variable-step series.
Each point at time t uses steps of size delta(t) = t (t <= 0.8) or t/2 (t >= 1.0).  Model:
    y(t, delta) = A(delta) cos(C(delta) t) + 1/2 - A(delta)       (y = 1/2 at t = 0 for every delta)
    C(delta) = C0 + a delta [+ b delta^2],   A(delta) = A0 + alpha delta [+ beta delta^2]
C0 is the frequency at zero step size.  Validated on noiseless fixed-step evolutions (known C0)
before being applied to the variable-step and noisy series."""
import json, sys, warnings
from itertools import product
from pathlib import Path
warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
import numpy as np
from scipy.optimize import least_squares

T = np.round(np.arange(9) * 0.2, 10); DEL = np.where(T <= 0.8, T, T / 2)


def make(nc, na):
    def f(p, t, d):
        C = p[0] + sum(p[1 + k] * d ** (k + 1) for k in range(nc))
        A = p[1 + nc] + sum(p[2 + nc + k] * d ** (k + 1) for k in range(na))
        return A * np.cos(C * t) + 0.5 - A
    return f, 2 + nc + na


def fit(t, d, y, s, nc, na, starts=(1.6, 1.8, 2.0, 2.2)):
    f, npar = make(nc, na); best = None
    for c0 in starts:
        p0 = np.r_[c0, np.zeros(nc), 0.11, np.zeros(na)]
        r = least_squares(lambda p: (f(p, t, d) - y) / s, p0, max_nfev=20000)
        if best is None or r.cost < best.cost: best = r
    J = best.jac; cov = np.linalg.pinv(J.T @ J)
    return best.x, np.sqrt(np.diag(cov)), 2 * best.cost, len(y) - npar


if __name__ == "__main__":
    same = np.load(REPO / "mass_scan_plot_data/ferm_num_m1p125_trot.npy")[:9]
    L = json.load(open(REPO / "data/zne_L3_exact.json"))
    print("noiseless variable-step series (sigma = 0.001):")
    for nc, na in [(1, 0), (1, 1), (2, 1), (1, 2), (2, 2)]:
        p, e, chi, dof = fit(T[1:], DEL[1:], same[1:], np.full(8, 1e-3), nc, na)
        print(f"  C(delta) order {nc}, A(delta) order {na}: C0 = {p[0]:.3f} +- {e[0]:.3f}  a = {p[1]:.3f}  chi2/{dof} = {chi:.1f}")
    for k in ("knitted", "direct"):
        y = np.array(L["L3"][k]); s = np.array(L["L3"][k + "_err"])
        for nc, na in [(1, 1), (2, 1)]:
            p, e, chi, dof = fit(T[1:], DEL[1:], y, s, nc, na)
            print(f"  ZNE {k:8s} order ({nc},{na}): C0 = {p[0]:.3f} +- {e[0]:.3f}  chi2/{dof} = {chi:.1f}")
