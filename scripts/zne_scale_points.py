#!/usr/bin/env python3
"""Readout-corrected, Gauss-law post-selected <n6> at each ZNE noise scale (1, 1.5, 2).

Same inputs and corrections as zne_exact_compare.py ("full" variant), but keeps the
per-scale values instead of only the extrapolation, so the figure can show the
points the extrapolation is drawn through.
  knitted:    exact quasi-probability sum over terms; shot error = std over the 10
              sampled replicas / sqrt(10) (16384 shots per term per replica)
  un-knitted: mean over the 10 transpiler seeds of the exact distributions; shot error
              = per-run shot std from 40 multinomial resamples of 16384 shots, readout
              correction redone on each, / sqrt(10), combined
              with the spread between the 10 transpiler seeds / sqrt(10)
Also stores the knitted replica values [slot, scale, replica] and the un-knitted per-seed
values [seed, slot, scale], so the extrapolated errors can be propagated replica by replica.
Writes data/zne_scale_points.json.
"""
import json, sys, warnings
from itertools import product
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import numpy as np
import rerun_sec5 as r
import calibration_drift as cd
from qiskit_aer import AerSimulator

r.LAYOUT = "line"
N = 12; MID = r.MID
SCALES = (1.0, 1.5, 2.0); LABEL = ("1", "1.5", "2")
SLOTS = [(1, e) for e in (0.2, 0.4, 0.6, 0.8)] + [(2, e) for e in (0.5, 0.6, 0.7, 0.8)]
idx = np.arange(2 ** N)
charge = sum(((idx >> q) & 1) for q in (0, 2, 8, 10)) + (1 - ((idx >> 4) & 1)) + (1 - ((idx >> 6) & 1))
sector = charge == 3
bit6 = ((idx >> (MID + 2)) & 1).astype(bool)


def full(v):  # zne_exact_compare.knitted_value(v, "full")
    v = v[1]
    return v[2] / v[3]


kn = np.full((8, 3), np.nan); kn_sem = np.full((8, 3), np.nan); kn_rep = np.full((8, 3, 10), np.nan)
for si, (steps, eps) in enumerate(SLOTS):
    n = 2 * steps
    pref = np.array([float(np.prod(e)) for e in product(*[[1/2, 1/2, -1/2, 1/2, -1/2, 1/2]] * n)])
    for ci, label in enumerate(LABEL):
        d = r.DATA / "zne_knitted" / f"s{label}" / f"step{steps}_eps{eps:g}"
        loaded = [np.load(d / f"term{j:04d}.npz") for j in range(6 ** n)]
        ex = np.einsum("j,jvk->vk", pref, np.array([f["exact"] for f in loaded]))
        rp = np.einsum("j,jrvk->rvk", pref, np.array([f["replicas"] for f in loaded]))
        kn[si, ci] = full(ex)
        kn_rep[si, ci] = [full(rp[i]) for i in range(rp.shape[0])]
        kn_sem[si, ci] = np.std(kn_rep[si, ci], ddof=1) / np.sqrt(rp.shape[0])
    print(f"knitted slot {si}: {np.round(kn[si], 4)}", flush=True)

line = r.line_layout()
dy = np.full((len(r.NOISY_SEEDS), 8, 3), np.nan); NDRAW = 40
shot_run = np.full_like(dy, np.nan)
for ci, (scale, label) in enumerate(zip(SCALES, LABEL)):
    nm = AerSimulator.from_backend(cd.scaled_washington(scale)()).options.noise_model
    inv = {q: np.linalg.inv(np.asarray(nm._local_readout_errors[(q,)].probabilities, float)) for q in line}
    for ri, seed in enumerate(r.NOISY_SEEDS):
        for si in range(8):
            f = np.load(r.DATA / "zne_direct_exact" / f"s{label}" / f"seed{seed}_slot{si}.npz")
            v = f["p"]; physical = [int(q) for q in f["physical"]]
            def corrected(dist):
                p = dist.reshape((2,) * N)
                for q, m in enumerate(physical):
                    axis = N - 1 - q
                    p = np.moveaxis(np.tensordot(inv[m].T, p, axes=([1], [axis])), 0, axis)
                w = p.reshape(-1)
                return w[bit6 & sector].sum() / w[sector].sum()
            dy[ri, si, ci] = corrected(v)
            # shot error of one 16384-shot run, by resampling the counts and redoing the correction
            rng = np.random.default_rng([seed, 13, ci, si])
            pv = np.clip(v, 0, None); pv = pv / pv.sum()
            draws = [corrected(rng.multinomial(r.NOISY_SHOTS, pv) / r.NOISY_SHOTS) for _ in range(NDRAW)]
            shot_run[ri, si, ci] = np.std(draws, ddof=1)
dn = np.nanmean(dy, 0)
dn_shot = np.sqrt(np.mean(shot_run ** 2, 0) / len(r.NOISY_SEEDS))   # sem of the mean over 10 runs
dn_seed = np.nanstd(dy, 0, ddof=1) / np.sqrt(len(r.NOISY_SEEDS))   # spread between transpiler seeds
dn_sem = np.sqrt(dn_shot ** 2 + dn_seed ** 2)
json.dump({"scales": SCALES, "t": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
           "knitted": kn.tolist(), "knitted_sem": kn_sem.tolist(),
           "direct": dn.tolist(), "direct_sem": dn_sem.tolist(),
           "direct_shot_sem": dn_shot.tolist(), "direct_seed_sem": dn_seed.tolist(),
           "knitted_replicas": kn_rep.tolist(), "direct_per_seed": dy.tolist()},
          open(r.DATA / "zne_scale_points.json", "w"), indent=1)
print("direct:", np.round(dn, 4))
