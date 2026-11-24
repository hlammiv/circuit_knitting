"""Systematics on the zero-noise points and on the fitted frequency, for both series.
(a) extrapolation model: spread over the pre-declared family {L3, Q3, sep-L3, sep-Q3, DN-E}
(b) calibration drift between the runs at different noise scales: each scale's true value is
    lambda (1 + d), d ~ N(0, 0.10) drawn independently per scale and shared by all times of
    that scale; the measured value at the nominal scale is shifted by slope * lambda * d,
    with the slope from the least-squares line.
Frequency: plain cosine with the 0.0107 model uncertainty (cosine miss on the noiseless series).
Writes data/zne_systematics.json."""
import io, contextlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.argv = [sys.argv[0], "0.5"]
with contextlib.redirect_stdout(io.StringIO()):
    import models as M
src = open(HERE / "freq_compare.py").read().split('print("1) choose')[0]
ns = {"__file__": str(HERE / "freq_compare.py")}; exec(src, ns)
F, fit, L, T, same9 = ns["F"], ns["fit"], ns["L"], ns["T"], ns["same"]
f, p0 = F["cosine"]; SMOD = 0.0107; FAM = ["L3", "Q3", "sep-L3", "sep-Q3", "DN-E"]; X = np.array([1.0, 1.5, 2.0])
same = same9[1:]


def C_of(y, e):
    s = np.sqrt(np.r_[1e-3, e] ** 2 + np.r_[0, np.full(8, SMOD)] ** 2)
    p, chi, _ = fit(f, p0, np.r_[0.5, y], s); return p[1], chi


out = {}
for key, mom in (("knitted", M.Kc), ("direct", M.Dc)):
    y0 = np.array(L["L3"][key]); e0 = np.array(L["L3"][key + "_err"])
    ys = np.array([e[key] for e in (L["scale1"], L["scale1.5"], L["scale2"])]).T      # [time, scale]
    # (a)
    zs = []
    for n in FAM:
        z = M.est(mom, n); zs.append(z if z.ndim == 1 else z.mean(0))
    zs = np.array(zs); sys_model = (zs.max(0) - zs.min(0)) / 2
    Cm = np.array([C_of(z, e0)[0] for z in zs])
    # (b)
    rng = np.random.default_rng(13); slope = np.polyfit(X, ys.T, 1)[0]                # per time
    dz, dC = [], []
    for _ in range(2000):
        d = rng.normal(0, 0.10, 3)
        yy = ys + (slope[:, None] * X[None, :] * d[None, :])
        z = np.array([np.polyval(np.polyfit(X, yy[i], 1), 0) for i in range(8)])
        dz.append(z - y0)
    dz = np.array(dz); sys_drift = dz.std(0)
    for k in range(300):
        dC.append(C_of(y0 + dz[k], e0)[0])
    C0, chi = C_of(y0, e0)
    out[key] = {"bias": (y0 - same).tolist(), "stat": e0.tolist(), "sys_model": sys_model.tolist(), "sys_drift": sys_drift.tolist(),
                "C": C0, "chi2": chi, "C_model_spread": float((Cm.max() - Cm.min()) / 2), "C_drift": float(np.std(dC))}
    tw = slice(4, 8)
    print(f"{key:8s} two-step bias {np.round(y0[tw] - same[tw], 4)}  stat {e0[tw].mean():.4f}  model {sys_model[tw].mean():.4f}  drift {sys_drift[tw].mean():.4f}")
    print(f"         one-step bias {np.round(y0[:4] - same[:4], 4)}  stat {e0[:4].mean():.4f}  model {sys_model[:4].mean():.4f}  drift {sys_drift[:4].mean():.4f}")
    print(f"         C = {C0:.3f}  model spread {out[key]['C_model_spread']:.3f}  drift {out[key]['C_drift']:.3f}  chi2/6 = {chi:.1f}")
pn = fit(f, p0, same9, np.sqrt(np.r_[1e-3, np.full(8, 0.004)] ** 2 + np.r_[0, np.full(8, SMOD)] ** 2))[0]
out["noiseless_C"] = float(pn[1]); print("noiseless C", round(pn[1], 3))
json.dump(out, open(HERE.parents[1] / "data/zne_systematics.json", "w"), indent=1)
