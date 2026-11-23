#!/usr/bin/env python3
"""Extrapolation against the measured Gauss-law survival instead of the nominal noise scale.

Noiseless circuits stay in the Gauss sector, so Nps(0) = 1 is known exactly, and the fully
mixed state has Nps = 5/16.  Define the survival fraction  s = (Nps - 5/16) / (1 - 5/16),  s(0)=1.
Signal D = Aps - Nps/2 (-> 0 when fully mixed).  Models, identical for both series:
  P : log|D| = log|D0| + alpha log s     (power law; pure depolarising gives D ~ s^alpha)
  Ls: D linear in s, evaluated at s = 1
then <n6>(0) = 1/2 + D0  (Nps(0) = 1).  Also curvature diagnostics of the ratio y(lam).
Errors: exact delta-method shot errors from var_terms.npz (independent scales), knitted at
16384 and 4x16384 per term; un-knitted 10 x 16384 plus seed spread.
"""
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
REPO = Path.home() / "Desktop/QC/circuit_knitting/circuit_knitting"
z = np.load(HERE / "moments.npz"); v = np.load(HERE / "var_terms.npz")
same = np.load(REPO / "mass_scan_plot_data/ferm_num_m1p125_trot.npy")[1:9]
NINF = 5 / 16
np.set_printoptions(precision=4, suppress=True, linewidth=160)
Kc = z["K"][:, :, 1]; Dc = z["D"][:, :, :, 1]                 # [slot, scale, 4], [seed, slot, scale, 4]


def DN(m):
    return m[..., 2] - m[..., 3] / 2, m[..., 3]


def fitP(d, n):
    s = (n - NINF) / (1 - NINF)
    x, yv = np.log(s), np.log(np.abs(d))
    xm, ym = x.mean(-1, keepdims=True), yv.mean(-1, keepdims=True)
    b = ((x - xm) * (yv - ym)).sum(-1) / ((x - xm) ** 2).sum(-1)
    return 0.5 + np.sign(d[..., 0]) * np.exp(ym[..., 0] - b * xm[..., 0])


def fitLs(d, n):
    s = (n - NINF) / (1 - NINF)
    sm, dm = s.mean(-1, keepdims=True), d.mean(-1, keepdims=True)
    b = ((s - sm) * (d - dm)).sum(-1) / ((s - sm) ** 2).sum(-1)
    return 0.5 + dm[..., 0] + b * (1 - sm[..., 0])


def lin3(y):
    return y @ np.linalg.pinv(np.vstack([np.ones(3), [1, 1.5, 2.]]).T)[0]


MODELS = {"L3 (nominal)": lambda m: lin3(m[..., 2] / m[..., 3]),
          "P (survival power)": lambda m: fitP(*DN(m)),
          "Ls (linear in survival)": lambda m: fitLs(*DN(m))}


def jac(f, m, h=1e-6):
    """d f / d(D, N) at each scale -> [..., scale, 2] via finite differences on moments."""
    out = []
    for ci in range(3):
        for a in range(2):
            mp = m.copy(); mm = m.copy()
            if a == 0:   # D += h  <=> Aps += h
                mp[..., ci, 2] += h; mm[..., ci, 2] -= h
            else:        # N += h with D fixed <=> Nps += h, Aps += h/2
                mp[..., ci, 3] += h; mp[..., ci, 2] += h / 2; mm[..., ci, 3] -= h; mm[..., ci, 2] -= h / 2
            out.append((f(mp) - f(mm)) / (2 * h))
    return np.stack(out, -1).reshape(*np.shape(f(m)), 3, 2)


# covariance of (D, N) per scale: knitted one replica at 16384/term, un-knitted one run
CK = np.array([np.einsum("j,jsab->sab", v[f"k{si}_c"] ** 2, v[f"k{si}_C"]) for si in range(8)]) / 16384
CD = v["d_C"] / 16384
y_lam = Kc[..., 2] / Kc[..., 3]; yd_lam = (Dc[..., 2] / Dc[..., 3]).mean(0)
print("exact second difference y(1) - 2y(1.5) + y(2):  K", np.round(y_lam @ [1, -2, 1], 5), "\n                                                D", np.round(yd_lam @ [1, -2, 1], 5))
print("its shot error (10x16384):  K", np.round(np.sqrt(np.einsum('tsab,s->t', np.zeros((8,3,2,2)), np.ones(3))+0), 1)[:0])
two = slice(4, 8)
for name, f in MODELS.items():
    k0 = f(Kc); Jk = jac(f, Kc)
    vk = np.einsum("tsa,tsab,tsb->t", Jk, CK, Jk)               # one replica
    dseed = f(Dc); d0 = dseed.mean(0); sd_seed = dseed.std(0, ddof=1) / np.sqrt(10)
    Jd = jac(f, Dc); vd = np.einsum("rtsa,rtsab,rtsb->rt", Jd, CD, Jd).mean(0) / 10
    ek1, ek4 = np.sqrt(vk / 10), np.sqrt(vk / 40); ed = np.hypot(np.sqrt(vd), sd_seed)
    bk, bd = k0 - same, d0 - same
    print(f"\n{name}")
    print("  K bias", np.round(bk, 4), "\n    err 10x16384", np.round(ek1, 4), " err 10x4x16384", np.round(ek4, 4))
    print("  D bias", np.round(bd, 4), "\n    err", np.round(ed, 4), " (seed", np.round(sd_seed, 4), ")")
    print(f"  two-step mean|bias|: K {np.abs(bk[two]).mean():.4f}  D {np.abs(bd[two]).mean():.4f};"
          f"  one-step: K {np.abs(bk[:4]).mean():.4f}  D {np.abs(bd[:4]).mean():.4f}")
    print(f"  sum (bias/err)^2 two-step [shot-free centrals => deterministic, not a chi2 draw]: "
          f"K(4x) {np.sum((bk[two]/ek4[two])**2):.1f}  K(1x) {np.sum((bk[two]/ek1[two])**2):.1f}  D {np.sum((bd[two]/ed[two])**2):.1f}")
    # survival exponent check
    if name.startswith("P"):
        for lab, m in (("K", Kc), ("D", Dc.mean(0))):
            d, n = DN(m); s = (n - NINF) / (1 - NINF)
            print(f"  {lab}: survival s at lam=1,1.5,2 (two-step):", np.round(s[4], 3), " alpha:",
                  np.round(np.polyfit(np.log(s[4]), np.log(np.abs(d[4])), 1)[0], 3))
