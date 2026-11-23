#!/usr/bin/env python3
"""Zero-noise models applied identically to both series, from moments.npz.

y = corrected Aps/Nps ("full").  Estimators (nodes lam = 1, 1.5, 2):
  L2  line through 1, 1.5 (paper)           L3  OLS line through all three
  Q3  quadratic (Richardson)                E2  exp. toward 1/2 through 1, 1.5
  E3fix exp. toward 1/2, LSQ in log(1/2-y) through all three
  sep-L3 / sep-Q3 / sep-E : extrapolate Aps and Nps separately, then the ratio
       (E: each moment decays exponentially toward its fully-mixed value)
Held-out diagnostic that does not use the noiseless answer: the same extrapolation applied
to Nps (the Gauss-law survival probability) must give 1 at zero noise.
Errors: knitted = std over the 10 replicas / sqrt(10) * KS (KS=1/2 as in the paper, or 1);
un-knitted = seed spread / sqrt(10) (+) shot (40 multinomial redraws per run, correction redone).
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
REPO = Path.home() / "Desktop/QC/circuit_knitting/circuit_knitting"
z = np.load(HERE / "moments.npz"); K, KR, D, MIX = z["K"], z["KR"], z["D"], z["mixed"]
same = np.load(REPO / "mass_scan_plot_data/ferm_num_m1p125_trot.npy")[1:9]
lam = np.array([1.0, 1.5, 2.0])
KS = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5


def lin3(y):  # y[..., 3]
    X = np.vstack([np.ones(3), lam]).T
    return (np.linalg.pinv(X) @ y[..., None])[..., 0, 0]


def ex(y, asym, npt):
    ls = np.log(np.clip(np.abs(y - asym), 1e-12, None))
    if npt == 2:
        return asym + np.sign(y[..., 0] - asym) * np.exp(3 * ls[..., 0] - 2 * ls[..., 1])
    return asym + np.sign(y[..., 0] - asym) * np.exp(lin3(ls))


W = {"L2": lambda y: y @ [3, -2, 0], "L3": lin3, "Q3": lambda y: y @ [6, -8, 3]}


def est(m, name):
    """m[..., scale, 4] corrected moments -> zero-noise <n6>."""
    y = m[..., 2] / m[..., 3]
    if name in W:
        return W[name](y)
    if name == "E2":
        return ex(y, 0.5, 2)
    if name == "E3":
        return ex(y, 0.5, 3)
    if name.startswith("DN-E"):
        npt = 2 if name == "DN-E2" else 3
        d = m[..., 2] - m[..., 3] / 2                       # signal, decays to 0 (fully mixed)
        return 0.5 + ex(d, 0.0, npt) / ex(m[..., 3], MIX[3], npt)
    kind = name.split("-")[1]
    if kind == "E":
        return ex(m[..., 2], MIX[2], 3) / ex(m[..., 3], MIX[3], 3)
    return W[kind](m[..., 2]) / W[kind](m[..., 3])


def nps0(m, name):
    """held-out: zero-noise Gauss-law survival, should be 1."""
    n = m[..., 3]
    if name.endswith("E") or name in ("E2", "E3", "DN-E2"):
        return ex(n, MIX[3], 2 if name.endswith("2") else 3)
    kind = name.split("-")[-1]
    return W[kind if kind in W else "L3"](n)


# direct shot redraws
rng = np.random.default_rng(1)
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
cache = HERE / "direct_draws.npy"
if cache.exists():
    DR = np.load(cache)
else:
    import rerun_sec5 as r, calibration_drift as cd
    from qiskit_aer import AerSimulator
    r.LAYOUT = "line"; Nq = 12; idx = np.arange(4096)
    charge = sum(((idx >> q) & 1) for q in (0, 2, 8, 10)) + (1 - ((idx >> 4) & 1)) + (1 - ((idx >> 6) & 1))
    sec = (charge == 3).astype(float); b6 = ((idx >> 6) & 1).astype(float)
    DR = np.zeros((10, 8, 3, 40, 4)); line = r.line_layout()
    for ci, (sc, lab) in enumerate(zip((1.0, 1.5, 2.0), ("1", "1.5", "2"))):
        nm = AerSimulator.from_backend(cd.scaled_washington(sc)()).options.noise_model
        inv = {q: np.linalg.inv(np.asarray(nm._local_readout_errors[(q,)].probabilities, float)) for q in line}
        for ri, seed in enumerate(r.NOISY_SEEDS):
            for si in range(8):
                f = np.load(r.DATA / "zne_direct_exact" / f"s{lab}" / f"seed{seed}_slot{si}.npz")
                pv = np.clip(f["p"], 0, None); pv /= pv.sum(); phys = [int(q) for q in f["physical"]]
                for k in range(40):
                    p = (rng.multinomial(16384, pv) / 16384).reshape((2,) * Nq)
                    for q, mm in enumerate(phys):
                        ax = Nq - 1 - q
                        p = np.moveaxis(np.tensordot(inv[mm].T, p, axes=([1], [ax])), 0, ax)
                    w = p.reshape(-1)
                    DR[ri, si, ci, k] = [w @ b6, w.sum(), w @ (b6 * sec), w @ sec]
    np.save(cache, DR)

Kc = K[:, :, 1]; KRc = np.moveaxis(KR[:, :, :, 1], 2, 0)       # KRc[rep, slot, scale, 4]
Dc = D[:, :, :, 1]                                             # [seed, slot, scale, 4]
DRc = np.moveaxis(DR, 3, 0)                                    # [draw, seed, slot, scale, 4]
names = ["L2", "L3", "Q3", "E2", "E3", "sep-L3", "sep-Q3", "sep-E", "DN-E2", "DN-E"]
print(f"knitted shot scale KS = {KS}")
print("unmitigated (scale 1) bias  K:", np.round(Kc[:, 0, 2] / Kc[:, 0, 3] - same, 4))
print("                            D:", np.round((Dc[:, :, 0, 2] / Dc[:, :, 0, 3]).mean(0) - same, 4))
rows = {}
for nm in names:
    k0 = est(Kc, nm); ks = np.std(est(KRc, nm), 0, ddof=1) / np.sqrt(10) * KS
    dseed = est(Dc, nm); d0 = dseed.mean(0); dsd = dseed.std(0, ddof=1) / np.sqrt(10)
    dsh = np.sqrt(np.mean(np.var(est(DRc, nm), 0, ddof=1), 0) / 10)
    dtot = np.hypot(dsd, dsh)
    bk, bd = k0 - same, d0 - same
    two = slice(4, 8); one = slice(0, 4)
    rows[nm] = (bk, ks, bd, dtot, dsh, dsd)
    nk = nps0(Kc, nm); nd = nps0(Dc, nm).mean(0)
    print(f"\n{nm}:")
    print("  knitted  bias", np.round(bk, 4), " err", np.round(ks, 4))
    print("  direct   bias", np.round(bd, 4), " err", np.round(dtot, 4), " (shot", np.round(dsh, 4), "seed", np.round(dsd, 4), ")")
    print(f"  chi2 vs noiseless, 8 times: K {np.sum((bk/ks)**2):.1f}  D {np.sum((bd/dtot)**2):.1f}   "
          f"two-step only: K {np.sum((bk[two]/ks[two])**2):.1f}  D {np.sum((bd[two]/dtot[two])**2):.1f}")
    print(f"  mean|bias| one-step K {np.abs(bk[one]).mean():.4f} D {np.abs(bd[one]).mean():.4f}; "
          f"two-step K {np.abs(bk[two]).mean():.4f} D {np.abs(bd[two]).mean():.4f}")
    # paired difference of |bias| over two-step times with errors
    diff = np.abs(bd[two]).mean() - np.abs(bk[two]).mean()
    e = np.sqrt(np.sum(ks[two]**2 + dtot[two]**2)) / 4
    print(f"  two-step mean|bias| difference D-K = {diff:.4f} +- {e:.4f} (errors treated independent across t)")
    print("  held-out Nps(0) (should be 1): K", np.round(nk, 4), " D", np.round(nd, 4))
np.save(HERE / "rows.npy", rows, allow_pickle=True)
