#!/usr/bin/env python3
"""Exact (analytic) shot covariance of the corrected signal D = Aps - Nps/2 and survival
Nps, per knitted term and per un-knitted run, from the stored exact distributions.
For a term with per-shot weight H(x) (readout inverse and mid-circuit sign folded in),
Cov of the n-shot mean = (E_p[H H^T] - mu mu^T) / n.  No sampling, so no replica noise.
Writes var_terms.npz: for each slot, scale: mu[j,2], C[j,2,2] (per shot), prefactor c_j;
and direct: mu[seed,slot,scale,2], C[seed,slot,scale,2,2].
Usage: var_analytic.py NPROC
"""
import hashlib, importlib.metadata, pickle, sys, warnings
from itertools import product
from multiprocessing import Pool
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
REPO = Path.home() / "Desktop/QC/circuit_knitting/circuit_knitting"
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
import numpy as np
import rerun_sec5 as r
import calibration_drift as cd
from improved.exact_sampling import analyze_term
from qiskit_aer import AerSimulator

r.LAYOUT = "line"; N = 12
LABEL = ("1", "1.5", "2"); SCALES = (1.0, 1.5, 2.0)
SLOTS = list(r.KNIT_RUNS)
idx = np.arange(2 ** N)
charge = sum(((idx >> q) & 1) for q in (0, 2, 8, 10)) + (1 - ((idx >> 4) & 1)) + (1 - ((idx >> 6) & 1))
sector = (charge == 3).astype(float); bit6 = ((idx >> (r.MID + 2)) & 1).astype(float)
G = np.stack([bit6 * sector - sector / 2, sector])           # D and Nps per final string
line = r.line_layout()
INV = []
for s in SCALES:
    nm = AerSimulator.from_backend(cd.scaled_washington(s)()).options.noise_model
    INV.append({q: np.linalg.inv(np.asarray(nm._local_readout_errors[(q,)].probabilities, float))
                for q in line if (q,) in nm._local_readout_errors})
versions = {p: importlib.metadata.version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime")}


def weights(final_phys, internal_phys, inv):
    """H[2, final, internal]: per-outcome weight after readout inversion (apply inv, not inv.T)."""
    k = len(internal_phys)
    sign = np.array([(-1) ** bin(j).count("1") for j in range(2 ** k)], float)
    out = []
    for g in G:
        h = np.outer(g, sign).reshape((2,) * N + (2,) * k)
        for i, q in enumerate(final_phys):
            m = inv.get(q)
            if m is not None:
                ax = N - 1 - i
                h = np.moveaxis(np.tensordot(m, h, axes=([1], [ax])), 0, ax)
        for j, q in enumerate(internal_phys):
            m = inv.get(q)
            if m is not None:
                ax = N + (k - 1 - j)
                h = np.moveaxis(np.tensordot(m, h, axes=([1], [ax])), 0, ax)
        out.append(h.reshape(2 ** N, 2 ** k))
    return np.array(out)


def moments(p, H):
    mu = np.einsum("fr,afr->a", p, H)
    second = np.einsum("fr,afr,bfr->ab", p, H, H)
    return mu, second - np.outer(mu, mu)


def cache_dir(steps, eps):
    fn = r.load_notebook_functions()
    circuit = r.circuit_for(fn, steps, eps, r.MASS)
    ic = circuit.copy(name="knit-input"); ic._base_name = "knit-input"
    conq, tarq = r.CUT
    comp = hashlib.sha256(pickle.dumps((ic, conq, tarq, True, 3, r.KNIT_TRANSPILER_SEED, versions, tuple(line)),
                                       protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()
    return REPO / ".cache" / "circuit_knitting" / comp


def one_term(job):
    steps, eps, j, cache = job
    num_cx = 2 * steps
    term = pickle.load(open(cache / f"batch-{j:05d}.pkl", "rb"))[0]
    st = analyze_term(term, num_cx, N)
    final_phys = [st.physical[st.final[num_cx + i]] for i in range(N)]
    internal_phys = [st.physical[q] for q, _ in st.internal]
    mu = np.zeros((3, 2)); C = np.zeros((3, 2, 2))
    for ci, lab in enumerate(LABEL):
        joint = np.load(r.DATA / "zne_joint" / f"s{lab}" / f"step{steps}_eps{eps:g}" / f"term{j:04d}.npz")["joint"].astype(float)
        joint = np.clip(joint, 0, None); joint /= joint.sum()
        mu[ci], C[ci] = moments(joint, weights(final_phys, internal_phys, INV[ci]))
    return mu, C


if __name__ == "__main__":
    out = {}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        for si, (steps, eps) in enumerate(SLOTS):
            n = 2 * steps
            pref = np.array([float(np.prod(e)) for e in product(*[[1/2, 1/2, -1/2, 1/2, -1/2, 1/2]] * n)])
            cache = cache_dir(steps, eps)
            res = pool.map(one_term, [(steps, eps, j, cache) for j in range(6 ** n)], chunksize=4)
            out[f"k{si}_mu"] = np.array([a for a, _ in res]); out[f"k{si}_C"] = np.array([b for _, b in res])
            out[f"k{si}_c"] = pref
            print("slot", si, flush=True)
    mu = np.zeros((10, 8, 3, 2)); C = np.zeros((10, 8, 3, 2, 2))
    for ci, lab in enumerate(LABEL):
        for ri, seed in enumerate(r.NOISY_SEEDS):
            for si in range(8):
                f = np.load(r.DATA / "zne_direct_exact" / f"s{lab}" / f"seed{seed}_slot{si}.npz")
                p = np.clip(f["p"], 0, None); p = (p / p.sum()).reshape(-1, 1)
                H = weights([int(q) for q in f["physical"]], [], INV[ci])
                mu[ri, si, ci], C[ri, si, ci] = moments(p, H)
    out["d_mu"] = mu; out["d_C"] = C
    np.savez(HERE / "var_terms.npz", **out)
    print("done")
