"""WIS at several clip percentiles, for every finished policy of a tab. Feeds the page (runs/<tab>/clip.json) and the ledger.

    ../venv/bin/python scripts/clip_analysis.py [tab] [--all-rewards] [--clips 0.25,0.5,0.75]

Each clip value c means percentiles c / (100 - c): step ratios are clipped there, and the trajectory product is
clipped to the same bounds (version C). "none" turns clipping off. Results are cached per experiment in clip_eval.json.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid as G
from vaso import track, wis

ap = argparse.ArgumentParser()
ap.add_argument("tab", nargs="?", default="grid_seed42")
ap.add_argument("--clips", default="0.25,0.5,0.75")
ap.add_argument("--all-rewards", action="store_true")
a = ap.parse_args()
clips = [c if c == "none" else float(c) for c in a.clips.split(",")]
label = lambda c: "none" if c == "none" else f"{c:g}/{100 - c:g}"

ctx = G.Ctx(track.ROOT / "runs" / a.tab)
te = ctx.test
specs = json.loads((ctx.dir / "tab.json").read_text())["experiments"]
clins = [e.name for e in sorted(ctx.dir.glob("clin_*")) if (e / "result.json").exists()]
p_clin = {c: np.load(ctx.dir / c / "p_test.npy") for c in clins}
page, ledger = {}, []
for spec in specs:
    d = ctx.dir / spec["name"]
    if spec["kind"] not in ("ar", "q") or spec.get("sizing") or not (d / "result.json").exists():
        continue
    cache = json.loads((d / "clip_eval.json").read_text()) if (d / "clip_eval.json").exists() else {}
    rewards = {"terminal": te.rewards["terminal"]}
    if a.all_rewards:
        rewards.update({k: te.rewards[k] for k in ("cd", "cd_total")})
        aux_dir = d if spec["kind"] == "ar" else ctx.dir / spec["aux_from"] if spec.get("aux_from") else None
        if aux_dir is not None:
            rewards["aux"] = np.load(aux_dir / "aux_test.npy")
    for variant in (["own"] if spec["kind"] == "ar" else list(G.PI_MODEL)):
        need = [(c, cl) for c in clins for cl in clips
                if not set(rewards) <= set(cache.get(f"{c}|{variant}|{label(cl)}", {}))]
        if need:
            pm = G.model_probs(ctx, spec, d, "test", variant)
            for c, cl in need:
                cache[f"{c}|{variant}|{label(cl)}"] = wis.evaluate(pm, p_clin[c], te.mask, rewards, clip_pct=None if cl == "none" else (cl, 100 - cl))
        for c in clins:
            row = page.setdefault(f"{spec['name']}|{c}|{variant}", {})
            for cl in clips:
                r = cache[f"{c}|{variant}|{label(cl)}"]
                g, t = r["diagnostics"], r["terminal"]
                row[label(cl)] = {"survival": {"wis": 100 * (1 + t["wis"] / 20), "diff": 5 * t["diff"], "ci": [5 * t["ci"][0], 5 * t["ci"][1]]},
                                  "ess_frac": g["ess_frac"], "ess_frac_steps": g["ess_frac_steps"], "frac_at_lo": g["frac_at_lo"], "frac_at_hi": g["frac_at_hi"],
                                  **{k: r[k] for k in ("aux", "cd", "cd_total") if k in r}}
                ledger += [{"tab": a.tab, "run": spec["name"], "pi_clin": c, "pi_model": variant, "split": "test", "reward": k, "clinician": v["clinician"],
                            "wis": v["wis"], "diff": v["diff"], "ci_lo": v["ci"][0], "ci_hi": v["ci"][1], "ess_frac": g["ess_frac"], "frac_at_lo": g["frac_at_lo"],
                            "frac_at_hi": g["frac_at_hi"], "clip_lo": g["clip_lo"], "clip_hi": g["clip_hi"], "n_trajectories": g["n_trajectories"], "seed": 42,
                            "estimator": f"wis_version_c@clip{label(cl)}"} for k, v in r.items() if k != "diagnostics"]
    G.atomic_write(d / "clip_eval.json", json.dumps(cache))

old = json.loads((ctx.dir / "clip.json").read_text()) if (ctx.dir / "clip.json").exists() else {"clips": [], "rows": {}}
for k, v in page.items():
    old["rows"].setdefault(k, {}).update(v)
old["clips"] = sorted(set(old["clips"]) | {label(c) for c in clips}, key=lambda s: (s == "none", float(s.split("/")[0]) if s != "none" else 0))
def finite(o):                                  # the page cannot parse NaN or Infinity
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, list):
        return [finite(v) for v in o]
    if isinstance(o, float):                   # five decimals keep the page file small; the ledger has full precision
        return round(o, 5) if np.isfinite(o) else None
    return o


G.atomic_write(ctx.dir / "clip.json", json.dumps(finite(old)))

# ledger: add only rows that are not there yet
path, key = track.ROOT / "results" / "ledger.csv", ("tab", "run", "pi_clin", "pi_model", "split", "reward", "estimator")
with open(path, newline="") as f:
    reader = csv.DictReader(f)
    fields, seen = reader.fieldnames, {tuple(r[k] for k in key) for r in reader}
now, commit = time.strftime("%Y-%m-%d %H:%M:%S"), track.commit()
new = [{"time": now, "commit": commit, **r} for r in ledger if tuple(str(r[k]) for k in key) not in seen]
with open(path, "a", newline="") as f:
    csv.DictWriter(f, fieldnames=fields).writerows(new)
print(f"{now} {a.tab}: clips {[label(c) for c in clips]}, {len(page)} policy settings, {len(new)} new ledger rows")
