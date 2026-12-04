"""Record every finished result of a tab in the append-only ledgers, and print and log a readable summary.

    ../venv/bin/python scripts/record_results.py [tab]

results/ledger.csv        one row per (tab, run, clinician policy, model probabilities, split, reward): WIS numbers
results/experiments.csv   one row per finished experiment: epochs, losses, time, summary
results/logs/<tab>_<time>.txt   the printed summary of this call (a new file each time)
Rows already in a ledger are never rewritten; only new ones are added.
"""
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vaso import track

tab = sys.argv[1] if len(sys.argv) > 1 else "grid_seed42"
d, res = track.ROOT / "runs" / tab, track.ROOT / "results"
(res / "logs").mkdir(parents=True, exist_ok=True)
specs = json.loads((d / "tab.json").read_text())["experiments"]
now, commit = time.strftime("%Y-%m-%d %H:%M:%S"), track.commit()
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def append(path, fields, rows, key):
    seen = set()
    if path.exists():
        with open(path, newline="") as f:
            seen = {tuple(r[k] for k in key) for r in csv.DictReader(f)}
    new = [r for r in rows if tuple(str(r[k]) for k in key) not in seen]
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not seen and f.tell() == 0:
            w.writeheader()
        w.writerows(new)
    return len(new)


exp_rows, wis_rows = [], []
for s in specs:
    x = d / s["name"]
    if (x / "error.txt").exists():
        say(f"FAILED {s['name']}: {(x / 'error.txt').read_text().strip().splitlines()[-1]}")
    if not (x / "result.json").exists():
        continue
    r = json.loads((x / "result.json").read_text())
    exp_rows.append({"time": now, "commit": commit, "tab": tab, "run": s["name"], "kind": s["kind"], "label": s["label"], "group": s["group"],
                     "epochs_run": r.get("epochs_run", ""), "best_epoch": r.get("best_epoch", ""), "heldout_loss": r.get("heldout_loss", ""),
                     "final_loss": r.get("final_loss", ""), "seconds": round(r.get("seconds", 0), 1), "summary": r.get("summary", ""),
                     "details": json.dumps({k: v for k, v in r.items() if k not in ("summary",)})})
    if (x / "eval.json").exists():
        for key, ev in json.loads((x / "eval.json").read_text()).items():
            split, clin, variant = key.split("|")
            g = ev["diagnostics"]
            for reward, v in ev.items():
                if reward != "diagnostics":
                    wis_rows.append({"time": now, "commit": commit, "tab": tab, "run": s["name"], "pi_clin": clin, "pi_model": variant, "split": split, "reward": reward,
                                     "clinician": v["clinician"], "wis": v["wis"], "diff": v["diff"], "ci_lo": v["ci"][0], "ci_hi": v["ci"][1],
                                     "ess_frac": g["ess_frac"], "frac_at_lo": g["frac_at_lo"], "frac_at_hi": g["frac_at_hi"], "clip_lo": g["clip_lo"], "clip_hi": g["clip_hi"],
                                     "n_trajectories": g["n_trajectories"], "seed": 42, "estimator": "wis_version_c"})
n1 = append(res / "experiments.csv", list(exp_rows[0]), exp_rows, ("tab", "run")) if exp_rows else 0
n2 = append(res / "ledger.csv", list(wis_rows[0]), wis_rows, ("tab", "run", "pi_clin", "pi_model", "split", "reward", "estimator")) if wis_rows else 0

say(f"{now}  tab {tab}  commit {commit}: {len(exp_rows)} of {len(specs)} experiments finished; added {n1} experiment rows and {n2} WIS rows to the ledgers")
say("\nExperiments")
for r in exp_rows:
    say(f"  {r['run']:22s} epochs {str(r['epochs_run']):>4s}  {r['seconds']:7.0f} s  {r['summary']}")
table = json.loads((d / "table.json").read_text()) if (d / "table.json").exists() else None
if table:
    st = table["settings"]
    c = table["clinician"]
    say(f"\nWIS on the UPMC test set, clinician policy {st['pi_clin']['default']}, Q-policy probabilities {st['pi_model']['default']} (all other settings are in ledger.csv)")
    say(f"  {'policy':22s} {'trained on':30s} {'auxiliary':>10s} {'CD':>8s} {'survival %':>22s} {'CD+terminal':>12s} {'ESS/N':>6s} {'lo/hi':>10s}")
    say(f"  {'clinicians (observed)':22s} {'':30s} {'':>10s} {c['cd']:8.2f} {c['survival']:22.1f} {c['cd_total']:12.2f}")
    for r in table["rows"]:
        if r["pi_clin"] != st["pi_clin"]["default"] or r["pi_model"] not in (None, st["pi_model"]["default"]):
            continue
        v = r["values"]
        sv = v["survival"]
        aux = f"{v['aux']['wis']:10.2f}" if "aux" in v else f"{'n/a':>10s}"
        say(f"  {r['name']:22s} {r['trained_on']:30s} {aux} {v['cd']['wis']:8.2f} {sv['wis']:6.1f} ({sv['diff']:+5.1f} [{sv['ci'][0]:+5.1f},{sv['ci'][1]:+5.1f}]) "
            f"{v['cd_total']['wis']:12.2f} {r['ess_frac']:6.3f} {r['frac_at_lo']:.2f}/{r['frac_at_hi']:.2f}{'  <- lambda chosen on validation' if r.get('selected') else ''}")
(res / "logs" / f"{tab}_{time.strftime('%Y%m%d_%H%M%S')}.txt").write_text("\n".join(lines) + "\n")
