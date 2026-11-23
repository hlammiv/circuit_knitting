#!/usr/bin/env python3
"""Collect the shot-free moments (A, N, Aps, Nps), raw and readout-corrected, for both
series at noise scales 1, 1.5, 2, and the knitted replica moments.  Read-only on data/.
  knitted:  sum_j c_j * term_j["exact"]          -> K[slot, scale, raw/corr, 4]
            sum_j c_j * term_j["replicas"]       -> KR[slot, scale, rep, raw/corr, 4]
  direct:   per seed, from the exact distribution -> D[seed, slot, scale, raw/corr, 4]
A = P(n6=1), N = total, Aps = P(n6=1 & Gauss), Nps = P(Gauss).  'full' value = corr Aps/Nps.
Writes moments.npz next to this script.
"""
import sys, warnings
from itertools import product
from pathlib import Path
warnings.filterwarnings("ignore")
REPO = Path.home() / "Desktop/QC/circuit_knitting/circuit_knitting"
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
import numpy as np
import rerun_sec5 as r
import calibration_drift as cd
from qiskit_aer import AerSimulator

r.LAYOUT = "line"; N = 12
LABEL = ("1", "1.5", "2"); SCALES = (1.0, 1.5, 2.0)
SLOTS = [(1, e) for e in (0.2, 0.4, 0.6, 0.8)] + [(2, e) for e in (0.5, 0.6, 0.7, 0.8)]
idx = np.arange(2 ** N)
charge = sum(((idx >> q) & 1) for q in (0, 2, 8, 10)) + (1 - ((idx >> 4) & 1)) + (1 - ((idx >> 6) & 1))
sector = (charge == 3).astype(float); bit6 = ((idx >> (r.MID + 2)) & 1).astype(float)

K = np.zeros((8, 3, 2, 4)); KR = np.zeros((8, 3, 10, 2, 4))
for si, (steps, eps) in enumerate(SLOTS):
    n = 2 * steps
    pref = np.array([float(np.prod(e)) for e in product(*[[1/2, 1/2, -1/2, 1/2, -1/2, 1/2]] * n)])
    for ci, lab in enumerate(LABEL):
        d = r.DATA / "zne_knitted" / f"s{lab}" / f"step{steps}_eps{eps:g}"
        fs = [np.load(d / f"term{j:04d}.npz") for j in range(6 ** n)]
        K[si, ci] = np.einsum("j,jvk->vk", pref, np.array([f["exact"] for f in fs]))
        KR[si, ci] = np.einsum("j,jrvk->rvk", pref, np.array([f["replicas"] for f in fs]))
    print("knitted", si, flush=True)

line = r.line_layout()
D = np.zeros((len(r.NOISY_SEEDS), 8, 3, 2, 4))
for ci, (scale, lab) in enumerate(zip(SCALES, LABEL)):
    nm = AerSimulator.from_backend(cd.scaled_washington(scale)()).options.noise_model
    inv = {q: np.linalg.inv(np.asarray(nm._local_readout_errors[(q,)].probabilities, float)) for q in line}
    for ri, seed in enumerate(r.NOISY_SEEDS):
        for si in range(8):
            f = np.load(r.DATA / "zne_direct_exact" / f"s{lab}" / f"seed{seed}_slot{si}.npz")
            v = f["p"]; phys = [int(q) for q in f["physical"]]
            p = v.reshape((2,) * N)
            for q, m in enumerate(phys):
                ax = N - 1 - q
                p = np.moveaxis(np.tensordot(inv[m].T, p, axes=([1], [ax])), 0, ax)
            for k, w in enumerate((v, p.reshape(-1))):
                D[ri, si, ci, k] = [w @ bit6, w.sum(), w @ (bit6 * sector), w @ sector]
np.savez(Path(__file__).with_name("moments.npz"), K=K, KR=KR, D=D,
         mixed=np.array([bit6.mean(), 1.0, (bit6 * sector).mean(), sector.mean()]))
print("done")
