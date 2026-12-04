"""Why does a policy trained on the clinician-designed (CD) + terminal reward show no gain in that reward under WIS?

    ../venv/bin/python scripts/cd_objective_check.py > results/logs/cd_objective_check_<date>.txt

For a set of policies, the CD + terminal return is estimated four ways on the UPMC test half:
  traj, undiscounted   the page's estimate: one clipped weight per patient, return summed over the whole stay
  traj, discounted     the same weights, return discounted at 0.95 from the first hour (the quantity Q-learning maximises)
  per-decision         weighted per-decision importance sampling: the reward of hour t is weighted by the product of
                       ratios up to hour t only (Precup et al. 2000), discounted at 0.95
  stratified           trajectory WIS within six bands of stay length, undiscounted
The all-patient autoregressive policy imitates the clinicians and serves as a control: its true value is close to the
observed one, so a large estimated difference for it measures the bias of the estimator. Aggregates only.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid as G
from vaso import track, wis

GAMMA, CLIP = 0.95, (2.5, 97.5)
ctx = G.Ctx(track.ROOT / "runs" / "grid_seed42"); te = ctx.test; m = te.mask; N, L = m.shape
tabs = {t: {e["name"]: e for e in json.loads((track.ROOT / "runs" / t / "tab.json").read_text())["experiments"]} for t in ("grid_seed42", "cql_main_seed42")}
T = m.sum(1); disc = GAMMA ** np.arange(L)
strata = np.digitize(T, [12, 24, 36, 48, 72], right=True)
draws = np.random.RandomState(42).randint(0, N, size=(500, N))
POLICIES = [("s1_ar_all", "control: imitation of all clinicians"), ("s2_ref_cd_total", "CD + terminal, no penalty"), ("s2_ref_cd_total_cql1", "CD + terminal, alpha 1"),
            ("s2_ref_cd_total_cql10", "CD + terminal, alpha 10 (chosen)"), ("s2_ref_cd_cql10", "CD, alpha 10 (chosen)"), ("s2_ref_terminal_cql1", "terminal, alpha 1 (chosen)"),
            ("s2_ar_lam1", "AR + terminal, no penalty"), ("s2_iqlearn_lam4_cql1", "IQ-Learn + 4 x terminal, alpha 1")]


def probs(name):
    tab = "grid_seed42" if name in tabs["grid_seed42"] else "cql_main_seed42"
    spec = tabs[tab][name]
    return G.model_probs(ctx, spec, track.ROOT / "runs" / tab / name, "test", "own" if spec["kind"] == "ar" else "softmax")


def ci(f):
    b = np.array([f(i) for i in draws])
    return f"{f(np.arange(N)):+6.1f} [{np.percentile(b, 2.5):+5.1f},{np.percentile(b, 97.5):+5.1f}]"


def estimates(pm, pc, r):
    """r: (N, L) reward, zero after the stay. Returns the four differences from the observed value, each with a 95% interval."""
    r = np.where(m, r, 0.0).astype(np.float64)
    w, ratios, (lo, hi) = wis.trajectory_weights(pm, pc, m, CLIP)
    W = np.clip(np.cumprod(ratios, axis=1), lo, hi)                      # weight of hour t: product of ratios up to t; constant after the stay ends
    R, D = r.sum(1), (r * disc).sum(1)
    traj = lambda y: (lambda i: (w[i] * y[i]).sum() / w[i].sum() - y[i].mean())
    pd = lambda i: (((W[i] * r[i]).sum(0) / W[i].sum(0)) * disc).sum() - D[i].mean()

    def strat(i):
        out = 0.0
        for k in range(6):
            s = strata[i] == k
            if s.any():
                out += s.mean() * ((w[i][s] * R[i][s]).sum() / w[i][s].sum() - R[i][s].mean())
        return out
    ess_t = [float(W[:, t].sum() ** 2 / (W[:, t] ** 2).sum() / N) for t in (0, 5, 11, 23, 47)]
    return ci(traj(R)), ci(traj(D)), ci(pd), ci(strat), float(w.sum() ** 2 / (w ** 2).sum() / N), ess_t, (R.mean(), D.mean())


for clin, label in (("clin_transformer_val", "main-table setting: transformer clinician model fit on validation"),
                    ("clin_linear_train", "workshop-like setting: linear clinician model on the state, fit on the training cohort")):
    pc = np.load(ctx.dir / clin / "p_test.npy")
    print(f"\n=== {label}; softmax over Q; clip {CLIP[0]}/{CLIP[1]}; reward CD + terminal")
    first = True
    for name, what in POLICIES:
        a, b, c, d, ess, ess_t, obs = estimates(probs(name), pc, te.rewards["cd_total"])
        if first:
            print(f"observed: undiscounted return {obs[0]:.1f}, discounted return {obs[1]:.1f}")
            print(f"{'policy':40s} {'traj, undiscounted':>22s} {'traj, discounted':>22s} {'per-decision, disc.':>22s} {'stratified, undisc.':>22s}  ESS/N  ESS/N of the weights at hour 1, 6, 12, 24, 48")
            first = False
        print(f"{what:40s} {a:>22s} {b:>22s} {c:>22s} {d:>22s}  {ess:.2f}   " + "  ".join(f"{x:.2f}" for x in ess_t))

pc = np.load(ctx.dir / "clin_transformer_val" / "p_test.npy")
print("\n=== components of the CD + terminal reward, per-decision estimate of the discounted return (main-table setting)")
comps = ("base", "lactate", "mbp", "sofa", "norepinephrine", "mortality")
print(f"{'policy':40s} " + " ".join(f"{c:>22s}" for c in comps))
obs = [float((np.where(m, te.rewards[c], 0) * disc).sum(1).mean()) for c in comps]
print(f"{'observed discounted return':40s} " + " ".join(f"{x:22.2f}" for x in obs))
for name, what in POLICIES:
    pm = probs(name)
    print(f"{what:40s} " + " ".join(f"{estimates(pm, pc, te.rewards[c])[2]:>22s}" for c in comps))
