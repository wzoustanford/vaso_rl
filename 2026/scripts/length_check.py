"""Do version C weights favour shorter stays? Weighted mean length and a length-stratified WIS, per policy.
    ../venv/bin/python scripts/length_check.py [tab] [clinician policy] [probabilities]
Strata: <= 24 h, 25-60 h, > 60 h. The stratified estimate is WIS within each stratum, averaged with the observed
stratum shares, so a shift of weight between strata cannot move it.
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
variant = sys.argv[3] if len(sys.argv) > 3 else "softmax"
ctx = G.Ctx(track.ROOT / "runs" / tab)
te, m = ctx.test, ctx.test.mask
pc = np.load(ctx.dir / clin / "p_test.npy")
S, T = (~te.died).astype(float), m.sum(1)
strata = [T <= 24, (T > 24) & (T <= 60), T > 60]
draws = np.random.RandomState(42).randint(0, len(te), size=(1000, len(te)))


def stratified(w, idx):
    s, t = S[idx], T[idx]
    out = 0.0
    for sel in (t <= 24, (t > 24) & (t <= 60), t > 60):
        if sel.any() and w[idx][sel].sum() > 0:
            out += sel.mean() * ((w[idx][sel] * s[sel]).sum() / w[idx][sel].sum() - s[sel].mean())
    return 100 * out


specs = [s for s in json.loads((ctx.dir / "tab.json").read_text())["experiments"]
         if s["kind"] in ("ar", "q") and not s.get("sizing") and (ctx.dir / s["name"] / "result.json").exists()]
out = {}
print(f"{tab}, clinician policy {clin}, probabilities {variant}; observed survival by stratum "
      + ", ".join(f"{100 * S[s].mean():.1f}% (n {int(s.sum())})" for s in strata) + f"; mean length {T.mean():.1f} h")
print(f"{'policy':26s} {'ESS/N':>6s} {'at lo':>5s} {'len':>5s} {'lo: <=24':>8s} {'25-60':>6s} {'>60':>5s} | {'WIS diff':>8s} | stratified diff [95% CI]")
for spec in specs:
    v = "own" if spec["kind"] == "ar" else variant
    pm = G.model_probs(ctx, spec, ctx.dir / spec["name"], "test", v)
    w, _, (lo, hi) = wis.trajectory_weights(pm, pc, m)
    at_lo = w <= lo
    b = np.array([stratified(w, i) for i in draws])
    r = {"ess_frac": float(w.sum() ** 2 / (w ** 2).sum() / len(w)), "frac_at_lo": float(at_lo.mean()),
         "weighted_mean_length": float((w * T).sum() / w.sum()), "frac_at_lo_by_length": [float(at_lo[s].mean()) for s in strata],
         "wis_diff": 100 * float(wis.wis(w, S) - S.mean()), "stratified_diff": stratified(w, np.arange(len(te))),
         "stratified_ci": [float(x) for x in np.percentile(b, [2.5, 97.5])]}
    out[f"{spec['name']}|{v}"] = r
    f = r["frac_at_lo_by_length"]
    print(f"{spec['name']:26s} {r['ess_frac']:6.3f} {r['frac_at_lo']:5.2f} {r['weighted_mean_length']:5.1f} {f[0]:8.2f} {f[1]:6.2f} {f[2]:5.2f} | "
          f"{r['wis_diff']:+8.1f} | {r['stratified_diff']:+5.1f} [{r['stratified_ci'][0]:+.1f}, {r['stratified_ci'][1]:+.1f}]")
G.atomic_write(ctx.dir / f"length_check_{clin}_{variant}.json", json.dumps(out, indent=1))

# ledger: one row per policy, on the terminal-reward scale used by the other rows (survival points = 5 x terminal difference)
import csv
import time

path, key = track.ROOT / "results" / "ledger.csv", ("tab", "run", "pi_clin", "pi_model", "split", "reward", "estimator")
with open(path, newline="") as f:
    reader = csv.DictReader(f)
    fields, seen = reader.fieldnames, {tuple(r[k] for k in key) for r in reader}
base, now, commit = -20 * (1 - S.mean()), time.strftime("%Y-%m-%d %H:%M:%S"), track.commit()
rows = []
for k, r in out.items():
    run, v = k.split("|")
    row = {"time": now, "commit": commit, "tab": tab, "run": run, "pi_clin": clin, "pi_model": v, "split": "test", "reward": "terminal",
           "clinician": base, "wis": base + r["stratified_diff"] / 5, "diff": r["stratified_diff"] / 5, "ci_lo": r["stratified_ci"][0] / 5,
           "ci_hi": r["stratified_ci"][1] / 5, "ess_frac": r["ess_frac"], "frac_at_lo": r["frac_at_lo"], "n_trajectories": len(te), "seed": 42,
           "estimator": "wis_version_c_length_stratified@clip0.5/99.5"}
    if tuple(str(row[x]) for x in key) not in seen:
        rows.append(row)
with open(path, "a", newline="") as f:
    csv.DictWriter(f, fieldnames=fields).writerows(rows)
print(f"{now} {tab}: {len(rows)} new ledger rows (length-stratified)")
