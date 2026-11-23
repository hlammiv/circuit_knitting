"""Un-knitted noise curve down to scale 0.25: which extrapolation model, fitted on scales
1, 1.5, 2 only, predicts the measured low-noise points (held out)?  Readout-corrected and
Gauss-law post-selected <n6>, mean over the 10 transpiler seeds, as in zne_scale_points.py.
Writes lowscale_direct.json next to this script."""
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
REPO = Path.home() / "Desktop/QC/circuit_knitting/circuit_knitting"
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
import numpy as np
import rerun_sec5 as r
import calibration_drift as cd
from qiskit_aer import AerSimulator

r.LAYOUT = "line"; N = 12; MID = r.MID
SC = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0); LAB = ("0.25", "0.5", "0.75", "1", "1.5", "2")
idx = np.arange(2 ** N)
charge = sum(((idx >> q) & 1) for q in (0, 2, 8, 10)) + (1 - ((idx >> 4) & 1)) + (1 - ((idx >> 6) & 1))
sector = charge == 3; bit6 = ((idx >> (MID + 2)) & 1).astype(bool)
line = r.line_layout()
Y = np.full((len(r.NOISY_SEEDS), 8, len(SC)), np.nan); NPS = np.full_like(Y, np.nan)
for ci, (s, lab) in enumerate(zip(SC, LAB)):
    nm = AerSimulator.from_backend(cd.scaled_washington(s)()).options.noise_model
    inv = {q: np.linalg.inv(np.asarray(nm._local_readout_errors[(q,)].probabilities, float)) for q in line}
    for ri, seed in enumerate(r.NOISY_SEEDS):
        for si in range(8):
            f = np.load(r.DATA / "zne_direct_exact" / f"s{lab}" / f"seed{seed}_slot{si}.npz")
            p = f["p"].reshape((2,) * N)
            for q, m in enumerate([int(x) for x in f["physical"]]):
                ax = N - 1 - q; p = np.moveaxis(np.tensordot(inv[m].T, p, axes=([1], [ax])), 0, ax)
            w = p.reshape(-1)
            Y[ri, si, ci] = w[bit6 & sector].sum() / w[sector].sum(); NPS[ri, si, ci] = w[sector].sum()
y = Y.mean(0); nps = NPS.mean(0)
same = np.load(REPO / "mass_scan_plot_data/ferm_num_m1p125_trot.npy")[1:9]
x = np.array(SC); fit = x >= 1.0; held = x < 1.0


def models(xf, yf):
    out = {}
    b, a = np.polyfit(xf, yf, 1); out["L3 line through 1,1.5,2"] = lambda t: a + b * t
    q = np.polyfit(xf, yf, 2); out["Q3 quadratic through 1,1.5,2"] = lambda t: np.polyval(q, t)
    s2 = (yf[1] - yf[0]) / 0.5; out["L2 line through 1,1.5"] = lambda t: yf[0] + s2 * (t - 1)
    b2, a2 = np.polyfit(xf, np.log(0.5 - yf), 1); out["E3 exponential to 1/2"] = lambda t: 0.5 - np.exp(a2 + b2 * t)
    return out


res = {"scales": SC, "y": y.tolist(), "nps": nps.tolist(), "same": same.tolist(), "models": {}}
print("two-step times; measured y at scale 0.25 / 0.5 / 0.75, noiseless:")
for i in range(4, 8):
    print(f"  t={1.0 + 0.2 * (i - 4):.1f}: {np.round(y[i, :3], 4)}  noiseless {same[i]:.4f}  (scale1 {y[i, 3]:.4f})")
names = list(models(x[fit], y[0, fit]).keys())
for nm_ in names:
    pred_err, zero_bias = [], []
    for i in range(8):
        m = models(x[fit], y[i, fit])[nm_]
        pred_err.append(m(x[held]) - y[i, held]); zero_bias.append(m(0.0) - same[i])
    pred_err = np.array(pred_err); zero_bias = np.array(zero_bias)
    res["models"][nm_] = {"heldout_err": pred_err.tolist(), "zero_bias": zero_bias.tolist()}
    print(f"{nm_:30s} held-out |error| two-step mean {np.abs(pred_err[4:]).mean():.4f} (at 0.25: {np.abs(pred_err[4:, 0]).mean():.4f})"
          f" | one-step {np.abs(pred_err[:4]).mean():.4f} | zero-noise |bias| two-step {np.abs(zero_bias[4:]).mean():.4f}")
# extrapolate from the low-noise points themselves (0.25, 0.5, 0.75, 1): how close does ZNE get?
for nm_, sel in (("L4 line through 0.25-1", x <= 1.0), ("L3 line through 0.25-0.75", held)):
    zb = [np.polyval(np.polyfit(x[sel], y[i, sel], 1), 0) - same[i] for i in range(8)]
    print(f"{nm_:30s} zero-noise |bias| two-step {np.abs(zb[4:]).mean():.4f}, one-step {np.abs(zb[:4]).mean():.4f}  (simulation-only diagnostic)")
print("survival N_ps two-step at scales:", np.round(nps[4:].mean(0), 3))
json.dump(res, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
