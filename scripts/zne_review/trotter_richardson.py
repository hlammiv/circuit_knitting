"""Would running every time at two step sizes recover the step-free frequency?  Noiseless test.
For each t in 0.2..1.6: y1 = one step of size t, y2 = two steps of size t/2 (both <= 2 steps, i.e.
within the knitting budget).  First-order Trotter error is O(delta), so y0 = 2*y2 - y1 removes it.
Also the second-order variant with a third point is not possible within two steps."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
import numpy as np
from scipy.optimize import curve_fit
import rerun_sec5 as r
from qiskit.quantum_info import Statevector
r.LAYOUT = "line"; fn = r.load_notebook_functions()
idx = np.arange(2 ** 12); bit = ((idx >> (r.MID + 2)) & 1).astype(bool)
def nf(steps, eps):
    c = fn["trotter_stepper"](steps, r.N_SITES, eps, r.MASS, r.MID).decompose().decompose()
    c.remove_final_measurements(inplace=True); return Statevector(c).probabilities()[bit].sum()
T = np.round(np.arange(9) * 0.2, 10)
y1 = np.array([0.5] + [nf(1, t) for t in T[1:]]); y2 = np.array([0.5] + [nf(2, t / 2) for t in T[1:]])
ex = np.array([nf(int(round(t / 0.025)), 0.025) if t > 0 else 0.5 for t in T])
cos = lambda t, A, C, D: A * np.cos(C * t) + D
for name, y in (("near-exact (eps 0.025)", ex), ("one step of size t", y1), ("two steps of size t/2", y2),
                ("Richardson 2*y2 - y1", 2 * y2 - y1), ("current variable-step series", np.r_[y1[:5], y2[5:]])):
    p, _ = curve_fit(cos, T, y, p0=[0.1, 2, 0.4]); res = np.abs(y - cos(T, *p)).max()
    print(f"{name:30s} C = {p[1]:.3f}  max|resid| {res:.4f}  max|y - exact| {np.abs(y - ex).max():.4f}")
np.savez(REPO / "data/trotter_richardson_noiseless.npz", t=T, y1=y1, y2=y2, exact=ex)
