#!/usr/bin/env python3
"""Exact shot errors (delta method on y = 1/2 + D/Nps) vs the 10-replica estimates; checks the
1/2 scaling, replica-count adequacy, equal-total-shot comparison and Neyman allocation.
Reads var_terms.npz, moments.npz, data/zne_scale_points.json."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
REPO = Path.home() / "Desktop/QC/circuit_knitting/circuit_knitting"
v = np.load(HERE / "var_terms.npz"); z = json.load(open(REPO / "data/zne_scale_points.json"))
n = 16384
np.set_printoptions(precision=5, suppress=True, linewidth=160)
kvar = np.zeros((8, 3)); kvar_ney = np.zeros((8, 3)); nterms = np.zeros(8)
for si in range(8):
    mu, C, c = v[f"k{si}_mu"], v[f"k{si}_C"], v[f"k{si}_c"]       # mu[j,scale,2], C[j,scale,2,2]
    M = np.einsum("j,jsa->sa", c, mu)                               # total D, N per scale
    g = np.stack([1 / M[:, 1], -M[:, 0] / M[:, 1] ** 2], 1)         # grad of D/N
    vj = np.einsum("sa,jsab,sb->js", g, C, g)                       # per-shot var of term j's contribution
    kvar[si] = np.einsum("j,js->s", c ** 2, vj) / n                 # one replica, n shots per term
    T = len(c); nterms[si] = T
    # Neyman: same total T*n shots, n_j propto |c_j| sqrt(v_j)   (per scale)
    kvar_ney[si] = (np.einsum("j,js->s", np.abs(c), np.sqrt(vj)) ** 2) / (T * n)
dmu, dC = v["d_mu"], v["d_C"]
g = np.stack([1 / dmu[..., 1], -dmu[..., 0] / dmu[..., 1] ** 2], -1)
dvar_run = np.einsum("rtsa,rtsab,rtsb->rts", g, dC, g) / n          # one 16384-shot run
dvar = dvar_run.mean(0) / 10                                        # mean of 10 seeds
ksem_exact = np.sqrt(kvar / 10)                                     # mean of 10 replicas, 16384/term
print("knitted sem, exact     :\n", ksem_exact)
print("knitted sem, 10 replicas:\n", np.array(z["knitted_sem"]))
ratio = np.array(z["knitted_sem"]) / ksem_exact
print("ratio replica/exact: mean %.3f, rms %.3f, min %.2f max %.2f" % (ratio.mean(), np.sqrt((ratio**2).mean()), ratio.min(), ratio.max()))
print("direct shot sem exact:\n", np.sqrt(dvar)); print("direct shot sem resampled:\n", np.array(z["direct_shot_sem"]))
# replica means vs exact central values: pull distribution
R = np.array(z["knitted_replicas"]); pulls = (R.mean(2) - np.array(z["knitted"])) / ksem_exact
print("pulls (replica mean - exact)/exact sem: chi2 = %.1f / 24" % np.sum(pulls ** 2))
# extrapolated errors (independent scales)
for name, w in (("L2", np.array([3, -2, 0.])), ("L3", np.array([5/6, 1/3, -1/6]) * 0 + np.linalg.pinv(np.vstack([np.ones(3), [1, 1.5, 2]]).T)[0]),
                ("Q3", np.array([6, -8, 3.]))):
    ek = np.sqrt(kvar @ w ** 2 / 10); ed = np.sqrt(dvar @ w ** 2)
    print(f"{name}: zero-noise shot error, 10 x 16384/term knitted vs 10 x 16384 un-knitted, two-step:"
          f" K {np.round(ek[4:], 4)}  D {np.round(ed[4:], 4)}")
# equal total shots: per-shot variance of each estimator at scale 1
tot_k = kvar[:, 0] * nterms * n          # var * total shots, one replica
tot_kn = kvar_ney[:, 0] * nterms * n
tot_d = dvar_run.mean(0)[:, 0] * n
print("per-total-shot variance (var x S) at scale 1, by slot:")
print("  knitted uniform:", np.round(tot_k, 2)); print("  knitted Neyman :", np.round(tot_kn, 2))
print("  un-knitted     :", np.round(tot_d, 3))
print("  knitted/un-knitted shot overhead, uniform:", np.round(tot_k / tot_d, 0), " Neyman:", np.round(tot_kn / tot_d, 0))
print("  Neyman variance gain:", np.round(kvar[:, 0] / kvar_ney[:, 0], 2))
np.savez(HERE / "var_summary.npz", kvar=kvar, kvar_ney=kvar_ney, dvar=dvar, dvar_run=dvar_run)
