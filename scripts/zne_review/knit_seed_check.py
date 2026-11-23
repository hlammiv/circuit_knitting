"""Do the knitted term circuits compile differently with other transpiler seeds?
Rebuilds the term circuits exactly as improved.experiment.circuit_knitter does, transpiles a sample
with KNIT_TRANSPILER_SEED (checked against the cache) and two other seeds, and compares."""
import pickle, sys, random
from itertools import product
from pathlib import Path
REPO = Path.home() / "Desktop/QC/circuit_knitting/circuit_knitting"
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
import numpy as np
import rerun_sec5 as r
from improved.experiment import knit_lister, flattener, _make_backend
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager

r.LAYOUT = "line"; fn = r.load_notebook_functions(); conq, tarq = r.CUT
import hashlib, importlib.metadata
_versions = {p: importlib.metadata.version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime")}
def slot_terms(steps, eps):   # copied from zne_more_shots.py (importing that module runs it)
    circuit = r.circuit_for(fn, steps, eps, r.MASS)
    ic = circuit.copy(name="knit-input"); ic._base_name = "knit-input"
    comp = hashlib.sha256(pickle.dumps((ic, conq, tarq, True, 3, r.KNIT_TRANSPILER_SEED, _versions, tuple(r.line_layout())),
                                       protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()
    return REPO / ".cache" / "circuit_knitting" / comp
backend = _make_backend(True)
def terms(steps, eps):
    circuit = r.circuit_for(fn, steps, eps, r.MASS); num_cx = 2 * steps
    nest, cur = [], 0
    for g in circuit.data:
        q = (g.qubits[0]._index, g.qubits[1]._index) if g.operation.name == "cx" else None
        if q == (tarq, conq): nest.append(knit_lister(circuit, conq, tarq, cur, num_cx)); cur += 1
        elif q == (conq, tarq): nest.append(knit_lister(circuit, tarq, conq, cur, num_cx)); cur += 1
        elif g.operation.name not in ("measure", "barrier"): nest.append([g])
    out = []
    for term in (flattener(t) for t in product(*nest)):
        c = QuantumCircuit(circuit.num_qubits, num_cx + circuit.num_qubits)
        for ins in term: c.append(ins)
        c.measure(range(circuit.num_qubits), range(num_cx, num_cx + circuit.num_qubits)); out.append(c)
    return out
def sig(c):
    return (c.count_ops().get("cx", 0) + c.count_ops().get("ecr", 0), c.depth(), tuple(sorted(c.count_ops().items())))
random.seed(0)
for steps, eps in ((1, 0.8), (2, 0.8)):
    T = terms(steps, eps); pick = range(len(T)) if len(T) <= 36 else sorted(random.sample(range(len(T)), 12))
    cache = slot_terms(steps, eps); bs = 8  # batch size used for the cache files
    cached = {}
    for f in sorted(cache.glob("batch-*.pkl")):
        b = int(f.stem.split("-")[1]); lst = pickle.load(open(f, "rb"))
        for k, c in enumerate(lst): cached[b * len(lst) + k] = c
        if len(cached) >= len(T): break
    res = {}
    for seed in (r.KNIT_TRANSPILER_SEED, 11, 777):
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=seed, initial_layout=r.line_layout())
        res[seed] = [pm.run(T[j]) for j in pick]
    same_cache = sum(sig(res[r.KNIT_TRANSPILER_SEED][n]) == sig(cached[j]) for n, j in enumerate(pick)) if cached else None
    for seed in (11, 777):
        ident = sum(res[seed][n] == res[r.KNIT_TRANSPILER_SEED][n] for n in range(len(pick)))
        dcx = [sig(res[seed][n])[0] - sig(res[r.KNIT_TRANSPILER_SEED][n])[0] for n in range(len(pick))]
        print(f"steps {steps}: seed {seed}: identical circuits {ident}/{len(pick)}; CX difference vs used seed: min {min(dcx)} max {max(dcx)} mean {np.mean(dcx):.2f}")
    print(f"steps {steps}: used-seed recompile matches cache signature for {same_cache}/{len(pick)} sampled terms (cache files: {len(list(cache.glob('batch-*.pkl')))})")
