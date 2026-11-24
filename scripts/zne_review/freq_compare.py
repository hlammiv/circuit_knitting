"""Same fitting function applied to the noiseless same-step series and to both noisy series; how
closely do the noisy fits reproduce the noiseless frequency?  Candidate functions are nearly-cosine
forms with a term that absorbs the change of step size between t = 0.8 and 1.0 (N_t = 1 -> 2).
The function is chosen by how well it describes the NOISELESS series (no noisy data used)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as C2
REPO = Path(__file__).resolve().parents[2]
T = np.round(np.arange(9) * 0.2, 10); two = (T > 0.9).astype(float)
same = np.load(REPO / "mass_scan_plot_data/ferm_num_m1p125_trot.npy")[:9]
L = json.load(open(REPO / "data/zne_L3_exact.json"))
F = {  # name: (function(p, t), starting point)
    "cosine": (lambda p, t: p[0] * np.cos(p[1] * t) + p[2], [-0.1, 2.3, 0.45]),
    "cosine + offset jump": (lambda p, t: p[0] * np.cos(p[1] * t) + p[2] + p[3] * two, [-0.1, 2.3, 0.45, 0.0]),
    "cosine + offset & amplitude jump": (lambda p, t: (p[0] + p[4] * two) * np.cos(p[1] * t) + p[2] + p[3] * two, [-0.1, 2.3, 0.45, 0.0, 0.0]),
    "cosine + phase jump": (lambda p, t: p[0] * np.cos(p[1] * t + p[3] * two) + p[2], [-0.1, 2.3, 0.45, 0.0]),
}


def fit(f, p0, y, s):
    best = None
    for c in (1.8, 2.1, 2.4, 2.7):
        q = list(p0); q[1] = c
        r = least_squares(lambda p: (f(p, T) - y) / s, q, max_nfev=20000)
        if best is None or r.cost < best.cost: best = r
    return best.x, 2 * best.cost, len(y) - len(best.x)


def boot(f, p, y, s, n=2000, seed=7):
    rng = np.random.default_rng(seed); Cs = []
    for _ in range(n):
        yb = y + rng.normal(0, s)                       # one draw per replica
        r = least_squares(lambda q: (f(q, T) - yb) / s, p, max_nfev=5000); Cs.append(r.x[1])
    return np.percentile(Cs, [16, 84])


print("1) choose the function on the noiseless series alone (max residual):")
for name, (f, p0) in F.items():
    p, _, _ = fit(f, p0, same, np.full(9, 1e-3))
    print(f"   {name:34s} C = {p[1]:.3f}   max|resid| = {np.abs(same - f(p, T)).max():.4f}")
out = {}
for name in ("cosine", "cosine + offset jump", "cosine + offset & amplitude jump"):
    f, p0 = F[name]; print(f"\n2) {name}: same function on all three series (zero-noise points, exact errors)")
    for k in ("knitted", "direct"):
        y = np.r_[0.5, L["L3"][k]]; s = np.r_[1e-3, L["L3"][k + "_err"]]
        pn, chin, dof = fit(f, p0, same, s)          # noiseless reference fitted with the same weights
        pk, chik, _ = fit(f, p0, y, s); lo, hi = boot(f, pk, y, s)
        out[f"{name}|{k}"] = {"C": pk[1], "C68": [lo, hi], "C_noiseless": pn[1], "chi2": chik, "dof": dof}
        print(f"   {k:8s} C = {pk[1]:.3f} [{lo:.3f}, {hi:.3f}]  vs noiseless {pn[1]:.3f}:  diff {pk[1] - pn[1]:+.3f}"
              f"  ({(pk[1] - pn[1]) / ((hi - lo) / 2):+.1f} sigma)   chi2/{dof} = {chik:.1f} (p = {C2.sf(chik, dof):.2g})")
json.dump(out, open(REPO / "data/freq_compare.json", "w"), indent=1)
