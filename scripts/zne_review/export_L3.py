"""Export per-time values and EXACT shot errors (delta method) for the figures:
points at noise scales 1, 1.5, 2 and the zero-noise value of the least-squares line through
them (L3), for both series.  Knitted errors are for 10 x 4 x 16384 shots per term, un-knitted
for 10 runs x 16384 shots plus the spread between the 10 compilations.
Writes data/zne_L3_exact.json."""
import io, contextlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.argv = [sys.argv[0], "0.5"]
with contextlib.redirect_stdout(io.StringIO()):
    import models as M
    import survival_x as S
Kc, Dc, same = M.Kc, M.Dc, M.same
out = {"t": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6], "same_step": same.tolist()}


def series(f):
    k0 = f(Kc); Jk = S.jac(f, Kc); ek = np.sqrt(np.einsum("tsa,tsab,tsb->t", Jk, S.CK, Jk) / 40)
    ds = f(Dc); d0 = ds.mean(0); sd = ds.std(0, ddof=1) / np.sqrt(10)
    Jd = S.jac(f, Dc); vd = np.einsum("rtsa,rtsab,rtsb->rt", Jd, S.CD, Jd).mean(0) / 10
    return (k0, ek), (d0, np.hypot(np.sqrt(vd), sd))


for name, f in [("L3", lambda m: M.est(m, "L3"))] + [(f"scale{s}", (lambda m, i=i: m[..., i, 2] / m[..., i, 3])) for i, s in enumerate(("1", "1.5", "2"))]:
    (k0, ek), (d0, ed) = series(f)
    out[name] = {"knitted": k0.tolist(), "knitted_err": ek.tolist(), "direct": d0.tolist(), "direct_err": ed.tolist()}
json.dump(out, open(HERE.parents[1] / "data/zne_L3_exact.json", "w"), indent=1)
for k in ("knitted", "direct"):
    b = np.array(out["L3"][k]) - same; e = np.array(out["L3"][k + "_err"])
    print(f"{k:8s} L3 bias {np.round(b, 4)}\n         err     {np.round(e, 4)}")
