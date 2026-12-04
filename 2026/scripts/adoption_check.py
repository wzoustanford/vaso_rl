import os, sys, numpy as np
sys.path.insert(0, os.path.expanduser("~/code/vaso_rl/2026")); sys.path.insert(0, os.path.expanduser("~/code/vaso_rl/2026/scripts"))
import run_grid as G
from vaso import track, data
ctx = G.Ctx(track.ROOT / "runs" / "grid_seed42"); te, m = ctx.test, ctx.test.mask
pc = np.load(ctx.dir / "clin_transformer_val" / "p_test.npy"); S = (~te.died).astype(float); T = m.sum(1).astype(float)
base = {f: te.states[:, 0, data.STATE_FEATURES.index(f)] for f in ("sofa", "lactate", "mbp", "age")}
print("survival by trajectory length:", {k: f"{100*S[s].mean():.1f}% (n={s.sum()})" for k, s in (("<=24h", T <= 24), ("25-60h", (T > 24) & (T <= 60)), (">60h", T > 60))})
print("clinician model: mean prob of the taken action", round(float(pc[m].mean()), 3), "| share of steps with prob < 0.05:", round(float((pc[m] < 0.05).mean()), 3))
draws = np.random.RandomState(42).randint(0, len(te), size=(1000, len(te)))
def est(w, y):
    d = (w[draws] * y[draws]).sum(1) / w[draws].sum(1) - y[draws].mean(1)
    return (w * y).sum() / w.sum() - y.mean(), *np.percentile(d, [2.5, 97.5])
names = [("s1_ar", "own"), ("s1_ar_all", "own"), ("s2_ar_aux", "softmax"), ("s2_ar_lam0.25", "softmax"), ("s2_ar_lam0.5", "softmax"), ("s2_ar_lam1", "softmax"),
         ("s2_ar_lam2", "softmax"), ("s2_ar_lam4", "softmax"), ("s2_ar_finetune", "softmax"), ("s2_ref_terminal", "softmax"), ("s2_ref_cd", "softmax"), ("s2_iqlearn_aux", "softmax"), ("s2_gcl_aux", "softmax")]
specs = {s["name"]: s for s in G.plan("survivors")}
print(f"{'policy':24s} {'alpha':>5s} {'ESS/N':>6s} {'ESS':>5s} | {'survival diff [95% CI]':>26s} | balance (weighted - observed): sofa0, lactate0, mbp0, age (train SD units); length (h)")
for name, v in names:
    if not (ctx.dir / name / "result.json").exists(): continue
    pm = G.model_probs(ctx, specs[name], ctx.dir / name, "test", v)
    rho = np.where(m, np.minimum(pm / (pc + 1e-10), 20.0), 1.0)          # step ratio capped at 20
    for alpha in (0.05, 0.1, 0.2):
        lw = np.where(m, np.log((1 - alpha) + alpha * rho), 0.0).sum(1); w = np.exp(lw - lw.max())
        ess = w.sum() ** 2 / (w ** 2).sum()
        d, lo, hi = est(w, S)
        bal = " ".join(f"{est(w, x)[0]:+.3f}{'*' if est(w, x)[1] > 0 or est(w, x)[2] < 0 else ' '}" for x in base.values())
        dl, llo, lhi = est(w, T)
        print(f"{name:24s} {alpha:5.2f} {ess/len(w):6.3f} {ess:5.0f} | {100*d:+6.1f} [{100*lo:+5.1f}, {100*hi:+5.1f}]{'  sig' if lo > 0 or hi < 0 else '     '} | {bal} ; {dl:+5.1f}{'*' if llo > 0 or lhi < 0 else ''}")
