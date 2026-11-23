#!/usr/bin/env python3
"""All zero-noise models (models.py, survival_x.py) with EXACT delta-method shot errors
(knitted at 4x16384/term and 16384/term, 10 replicas; un-knitted 10 x 16384 + seed spread),
per-time biases vs the noiseless same-step values, two-step summaries, and the held-out
diagnostics (one-step |bias|; Gauss survival Nps(0) = 1).  Shot-free centrals: the biases
are exact properties of the noise model; the errors are what the stated budget would give."""
import io, contextlib, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.argv = [sys.argv[0], "0.5"]
with contextlib.redirect_stdout(io.StringIO()):
    import models as M
    import survival_x as S
same = M.same; Kc, Dc = M.Kc, M.Dc; two = slice(4, 8)
F = {n: (lambda m, n=n: M.est(m, n)) for n in ["L2", "L3", "Q3", "E2", "E3", "sep-L3", "sep-Q3", "DN-E2", "DN-E"]}
F["P-surv"] = S.MODELS["P (survival power)"]
rows = []
print(f"{'model':8s} {'K 2-step bias':>30s} {'eK(4x)':>7s} {'eK(1x)':>7s} | {'D 2-step bias':>30s} {'eD':>7s} | 1-step|b| K/D | K-D mean|b| +- (4x)")
for n, f in F.items():
    k0 = f(Kc); Jk = S.jac(f, Kc); vk = np.einsum("tsa,tsab,tsb->t", Jk, S.CK, Jk)
    ds = f(Dc); d0 = ds.mean(0); sd = ds.std(0, ddof=1) / np.sqrt(10)
    Jd = S.jac(f, Dc); vd = np.einsum("rtsa,rtsab,rtsb->rt", Jd, S.CD, Jd).mean(0) / 10
    ek4, ek1, ed = np.sqrt(vk / 40), np.sqrt(vk / 10), np.hypot(np.sqrt(vd), sd)
    bk, bd = k0 - same, d0 - same
    diff = np.abs(bd[two]).mean() - np.abs(bk[two]).mean(); e = np.sqrt(np.sum(ek4[two]**2 + ed[two]**2)) / 4
    print(f"{n:8s} {np.array2string(bk[two], precision=4, suppress_small=True):>30s} {ek4[two].mean():7.4f} {ek1[two].mean():7.4f} | "
          f"{np.array2string(bd[two], precision=4, suppress_small=True):>30s} {ed[two].mean():7.4f} | "
          f"{np.abs(bk[1:4]).mean():.4f}/{np.abs(bd[1:4]).mean():.4f} | {diff:+.4f} +- {e:.4f}  "
          f"S(b/e)^2 2-step K {np.sum((bk[two]/ek4[two])**2):5.1f} D {np.sum((bd[two]/ed[two])**2):5.1f}")
print("(one-step |bias| over t=0.4-0.8; t=0.2 excluded: signal ~0.015 makes log models singular)")
print("unmitigated full (scale 1) bias K", np.round(Kc[:, 0, 2] / Kc[:, 0, 3] - same, 4), " D", np.round((Dc[:, :, 0, 2] / Dc[:, :, 0, 3]).mean(0) - same, 4))
print("Gauss-law survival at scale 1, two-step: K %.3f  D %.3f" % (Kc[4, 0, 3], Dc[:, 4, 0, 3].mean()))
print("signal retained (1/2-y)/(1/2-y0) at scale 1, two-step: K", np.round((0.5 - Kc[4:, 0, 2] / Kc[4:, 0, 3]) / (0.5 - same[4:]), 3),
      " D", np.round((0.5 - (Dc[:, 4:, 0, 2] / Dc[:, 4:, 0, 3]).mean(0)) / (0.5 - same[4:]), 3))
