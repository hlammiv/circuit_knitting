"""Why the 9-point variable-step series has no single frequency: each point lies on a
different fixed-step evolution.  Noiseless statevector, m = 1.125.
Writes paper/figures/why_varstep.png (diagnostic, not a paper figure)."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import rerun_sec5 as r
from qiskit.quantum_info import Statevector
r.LAYOUT = "line"; fn = r.load_notebook_functions()
idx = np.arange(2 ** 12); bit = ((idx >> (r.MID + 2)) & 1).astype(bool)
def nf(steps, eps):
    c = fn["trotter_stepper"](steps, r.N_SITES, eps, r.MASS, r.MID).decompose().decompose()
    c.remove_final_measurements(inplace=True); return Statevector(c).probabilities()[bit].sum()
cos = lambda t, A, C, D: A * np.cos(C * t) + D
fig, ax = plt.subplots(figsize=(7, 4.3))
cols = {0.025: "#000000", 0.2: "#56B4E9", 0.4: "#009E73", 0.5: "#CC79A7", 0.6: "#E69F00", 0.8: "#D55E00"}
for eps, c in cols.items():
    n = int(round(1.6 / eps)) if eps > 0.03 else 64
    t = np.arange(n + 1) * eps; y = np.array([nf(k, eps) for k in range(n + 1)])
    p, _ = curve_fit(cos, t, y, p0=[0.1, 2, 0.4])
    lab = "near-exact ($\\epsilon=0.025$)" if eps < 0.03 else f"fixed step $\\epsilon={eps}$"
    ax.plot(t, y, "-" if eps < 0.03 else "o-", color=c, lw=1.4 if eps < 0.03 else 0.9, ms=3.5,
            label=f"{lab}: cosine fit $C={p[1]:.2f}$", zorder=1)
T = np.round(np.arange(9) * 0.2, 10)
V = np.array([nf(0, 0)] + [nf(1, t) for t in T[1:5]] + [nf(2, t / 2) for t in T[5:]])
p, _ = curve_fit(cos, T, V, p0=[0.1, 2, 0.4])
ax.plot(T, V, "X", ms=10, color="#555555", mec="white", zorder=5, label=f"our 9 points (1 step of $t$, then 2 of $t/2$): $C={p[1]:.2f}$")
for t, y, lab in zip(T[1:], V[1:], ["$\\epsilon$=0.2", "0.4", "0.6", "0.8", "0.5", "0.6", "0.7", "0.8"]):
    ax.annotate(lab, (t, y), textcoords="offset points", xytext=(6, -12), fontsize=7, color="#555555")
ax.set_xlabel("$t$"); ax.set_ylabel(r"$\langle N_f\rangle$, noiseless"); ax.set_xlim(-0.05, 1.7); ax.grid(alpha=0.25)
ax.legend(fontsize=7, loc="lower left"); fig.tight_layout()
fig.savefig(REPO / "paper/figures/why_varstep.png", dpi=150); print("ok")
