"""Why is ESS/N low? Weight diagnostics for finished policies, and two WIS-based alternatives.
    ../venv/bin/python scripts/ess_analysis.py [tab] [clinician policy]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid as G
from vaso import track, wis

tab = sys.argv[1] if len(sys.argv) > 1 else "grid_seed42"
clin = sys.argv[2] if len(sys.argv) > 2 else "clin_transformer_val"
ctx = G.Ctx(track.ROOT / "runs" / tab)
te, m = ctx.test, ctx.test.mask
pc = np.load(ctx.dir / clin / "p_test.npy")
S = (~te.died).astype(float)                       # survival, one per trajectory
T = m.sum(1)
specs = [s for s in json.loads((ctx.dir / "tab.json").read_text())["experiments"] if s["kind"] in ("ar", "q") and not s.get("sizing") and (ctx.dir / s["name"] / "result.json").exists()]
rng = np.random.RandomState(42)
draws = rng.randint(0, len(te), size=(1000, len(te)))


def kish(w):
    return float(w.sum() ** 2 / (w ** 2).sum() / len(w))


def log_kish(logw):                                # the same, from log weights, without overflow
    a = logw - logw.max()
    return float(np.exp(2 * np.log(np.exp(a).sum()) - np.log(np.exp(2 * a).sum())) / len(a))


def boot(w, y):                                    # self-normalised estimate minus observed mean, 95% interval
    d = (w[draws] * y[draws]).sum(1) / w[draws].sum(1) - y[draws].mean(1)
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


out = {}
for spec in specs:
    for variant in (["own"] if spec["kind"] == "ar" else list(G.PI_MODEL)):
        pm = G.model_probs(ctx, spec, ctx.dir / spec["name"], "test", variant)
        rho = np.where(m, pm / (pc + 1e-10), 1.0)
        logw = np.where(m, np.log(np.maximum(rho, 1e-300)), 0.0).sum(1)
        w_c, _, (lo, hi) = wis.trajectory_weights(pm, pc, m)
        r = {"step_ratio_quantiles": [float(x) for x in np.percentile(rho[m], [1, 10, 50, 90, 99])],
             "share_steps_ratio_below_0.1": float((rho[m] < 0.1).mean()),
             "log_weight_sd": float(logw.std()), "ess_unclipped": log_kish(logw), "ess_version_c": kish(w_c),
             "abs_ess_version_c": kish(w_c) * len(te), "at_lo": float((w_c <= lo).mean()), "at_hi": float((w_c >= hi).mean()),
             "clip": [lo, hi],
             "ess_c_by_length": [kish(w_c[sel]) for sel in (T <= 24, (T > 24) & (T <= 60), T > 60)],
             "survival_c": 100 * wis.wis(w_c, S), "survival_c_ci": [100 * x for x in boot(w_c, S)]}
        # (1) mixture policy: follow the model with probability alpha at every step, the clinician otherwise.
        #     Its step ratio is (1 - alpha) + alpha * rho, so no clipping is needed.
        r["mixture"] = {}
        for alpha in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
            lw = np.where(m, np.log((1 - alpha) + alpha * rho), 0.0).sum(1)
            w = np.exp(lw - lw.max())
            r["mixture"][alpha] = {"ess": kish(w), "abs_ess": kish(w) * len(te), "survival_diff": 100 * (wis.wis(w, S) - S.mean()),
                                   "ci": [100 * x for x in boot(w, S)]}
        # (2) slope at alpha = 0: d/d alpha of the mixture's survival = Cov(S, sum_t (rho_t - 1)); a sum, not a product.
        g = np.where(m, np.clip(rho, 0, 20) - 1, 0.0).sum(1)
        slope = lambda idx: np.mean((S[idx] - S[idx].mean()) * (g[idx] - g[idx].mean()))
        b = np.array([slope(i) for i in draws])
        r["slope"] = {"value": 100 * float(slope(np.arange(len(te)))), "ci": [100 * float(x) for x in np.percentile(b, [2.5, 97.5])],
                      "per_step": 100 * float(slope(np.arange(len(te))) / T.mean())}
        out[f"{spec['name']}|{variant}"] = r

G.atomic_write(ctx.dir / f"ess_analysis_{clin}.json", json.dumps(out, indent=1))
print(f"clinician policy {clin}; {len(te)} test trajectories, mean length {T.mean():.1f}, observed survival {100 * S.mean():.1f}%")
print(f"{'policy | probabilities':34s} {'q10':>6s} {'q50':>6s} {'<0.1':>5s} {'sd logw':>7s} {'ESS raw':>8s} {'ESS C':>6s} {'abs':>5s} {'lo':>5s} {'hi':>5s} | mixture a=.05 ESS, surv diff [CI] | a=.2 ESS, diff [CI] | slope [CI]")
for k, r in out.items():
    q, a, b2 = r["step_ratio_quantiles"], r["mixture"][0.05], r["mixture"][0.2]
    print(f"{k:34s} {q[1]:6.3f} {q[2]:6.2f} {r['share_steps_ratio_below_0.1']:5.2f} {r['log_weight_sd']:7.1f} {r['ess_unclipped']:8.4f} {r['ess_version_c']:6.3f} "
          f"{r['abs_ess_version_c']:5.0f} {r['at_lo']:5.2f} {r['at_hi']:5.2f} | {a['ess']:.2f} {a['survival_diff']:+5.1f} [{a['ci'][0]:+.1f},{a['ci'][1]:+.1f}] | "
          f"{b2['ess']:.3f} {b2['survival_diff']:+5.1f} [{b2['ci'][0]:+.1f},{b2['ci'][1]:+.1f}] | {r['slope']['value']:+6.1f} [{r['slope']['ci'][0]:+.1f},{r['slope']['ci'][1]:+.1f}]")
