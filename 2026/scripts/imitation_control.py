"""Does WIS return the observed value for a policy that imitates the same clinicians as the clinician model?

    ../venv/bin/python scripts/imitation_control.py > results/logs/imitation_control_<date>.txt

The clinician model in the ratio (clin_transformer_val) is a transformer fitted to UPMC validation patients (seed 43).
Controls, each used as the evaluated policy against that model, on the UPMC test half:
  same clinicians, new seeds   the same model fitted again to the same UPMC validation patients (seeds 44, 45)
  train + validation           the stored clinician model fitted to both cohorts
  other hospitals              the all-patient autoregressive policy, fitted to eICU + MIMIC-IV only
If the two models gave the same probabilities every ratio would be 1 and WIS would return the observed value.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid as G
from vaso import behaviour, track, wis
from vaso.irl import ar

ctx = G.Ctx(track.ROOT / "runs" / "grid_seed42"); te = ctx.test; m = te.mask; T = m.sum(1)
pc = np.load(ctx.dir / "clin_transformer_val" / "p_test.npy")
out = track.ROOT / "runs" / "controls"; out.mkdir(exist_ok=True)
policies = {}
for seed in (44, 45):
    f = out / f"clin_transformer_val_seed{seed}_p_test.npy"
    if not f.exists():
        policy, info = behaviour.fit_network("transformer", ctx.val, ctx.device, seed=seed)
        np.save(f, ar.taken(policy(te), te))
    policies[f"same clinicians (UPMC validation), seed {seed}"] = np.load(f)
policies["train + validation"] = np.load(ctx.dir / "clin_transformer_both" / "p_test.npy")
policies["other hospitals (eICU + MIMIC-IV)"] = np.exp(ar.taken(np.load(ctx.dir / "s1_ar_all" / "logp_test.npy"), te))
surv = 100 * (~te.died).astype(float)
cd, cdt = (np.where(m, te.rewards[k], 0).sum(1).astype(float) for k in ("cd", "cd_total"))
draws = np.random.RandomState(42).randint(0, len(T), size=(1000, len(T)))
print(f"observed: survival {surv.mean():.1f}%, CD return {cd.mean():.1f}, CD + terminal return {cdt.mean():.1f}, mean stay {T.mean():.1f} h; clinician model log-probability per step {np.log(pc[m]).mean():.3f}")
for clip in ((0.5, 99.5), (2.5, 97.5)):
    print(f"\nclip {clip[0]}/{clip[1]}")
    print(f"{'evaluated policy':44s} {'log-prob/step':>13s} {'mean log ratio/step':>19s} {'ESS/N':>6s} {'at lo/hi':>10s} {'weighted stay':>13s} {'survival':>22s} {'CD + terminal':>24s}")
    for name, pm in policies.items():
        w, _, (lo, hi) = wis.trajectory_weights(pm, pc, m, clip)
        d = lambda y: (lambda b: f"{wis.wis(w, y) - y.mean():+6.1f} [{np.percentile(b, 2.5):+5.1f},{np.percentile(b, 97.5):+5.1f}]")(
            (w[draws] * y[draws]).sum(1) / w[draws].sum(1) - y[draws].mean(1))
        print(f"{name:44s} {np.log(pm[m]).mean():13.3f} {np.log(pm[m] / pc[m]).mean():19.3f} {w.sum() ** 2 / (w ** 2).sum() / len(w):6.2f} "
              f"{np.mean(w <= lo):5.2f}/{np.mean(w >= hi):.2f} {(w * T).sum() / w.sum():13.1f} {d(surv):>22s} {d(cdt):>24s}")
