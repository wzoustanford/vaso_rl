"""Milestone M1: autoregressive models (survivors, all patients), clinician-policy options, first WIS numbers.
Run from 2026/:  ../venv/bin/python scripts/m1_checks.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vaso import behaviour, data, track, train, wis
from vaso.irl import ar
from vaso.model import CausalTransformer

TAG = sys.argv[1] if len(sys.argv) > 1 else "m1"
device = train.pick_device()
tr, va, te = data.load(os.path.expanduser("~/Downloads/sample_data_oviss.csv"),
                       os.path.expanduser("~/Downloads/oviss_sample_upmc.csv"))
out = {"device": device}


def train_ar(name, split, seed=42):
    torch.manual_seed(seed)
    model = CausalTransformer()
    inner, held = data.split_off(split, 0.1, seed)
    run = track.Run(f"{TAG}_{name}", {"objective": "ar", "patients": len(inner), "seed": seed})
    info = train.fit(model, ar.loss, inner, held, device=device, seed=seed, run=run)
    torch.save(model.state_dict(), run.dir / "model.pt")
    print(f"{name}: {info}", flush=True)
    out[name] = info
    return model


def accuracy(pred, split, where):
    return float((pred == split.actions)[where].mean())


models = {"ar_survivors": train_ar("ar_survivors", tr.subset(~tr.died)), "ar_all": train_ar("ar_all", tr)}
log_pi = {k: ar.log_policy(m, te, device) for k, m in models.items()}

# accuracy against "repeat the last action"
prev = np.concatenate([np.zeros((len(te), 1), int), te.actions[:, :-1]], 1)
later = te.mask.copy(); later[:, 0] = False
change = later & (te.actions != prev)
out["accuracy"] = {"repeat_last": {"steps_after_first": accuracy(prev, te, later), "change_steps": 0.0},
                   **{k: {"all_steps": accuracy(v.argmax(-1), te, te.mask), "steps_after_first": accuracy(v.argmax(-1), te, later),
                          "change_steps": accuracy(v.argmax(-1), te, change),
                          "mean_log_prob": float(ar.taken(v, te)[te.mask].mean())} for k, v in log_pi.items()}}
out["change_step_share"] = float(change.sum() / later.sum())
print(json.dumps(out["accuracy"], indent=1), flush=True)

# clinician-policy options
fit_sets = {"train": tr, "val": va, "both": data.merge(tr, va)}
rows, out["pi_clin"] = [], {}
for kind in ("linear", "dnn", "transformer"):
    for fit_name, fit_split in fit_sets.items():
        t0 = time.time()
        if kind == "linear":
            policy, info = behaviour.fit_linear(fit_split)
        else:
            policy, info = behaviour.fit_network(kind, fit_split, device, run=track.Run(f"{TAG}_clin_{kind}_{fit_name}", {"kind": kind, "fit": fit_name}))
        p_all = policy(te)
        p_clin = ar.taken(p_all, te)
        key = f"{kind}/{fit_name}"
        out["pi_clin"][key] = {"test_mean_log_prob": float(np.log(p_clin[te.mask]).mean()),
                               "test_accuracy": accuracy(p_all.argmax(-1), te, te.mask), "seconds": time.time() - t0, **info}
        for name, lp in log_pi.items():
            rewards = {"cd": te.rewards["cd"], "terminal": te.rewards["terminal"], "cd_total": te.rewards["cd_total"],
                       "aux": ar.auxiliary_reward(lp, te)}
            res = wis.evaluate(np.exp(ar.taken(lp, te)), p_clin, te.mask, rewards)
            d = res.pop("diagnostics")
            out.setdefault("wis", {})[f"{name}|{key}"] = {**res, "diagnostics": d}
            rows += [{"run": f"{TAG}_{name}", "policy": name, "pi_clin": kind, "pi_clin_fit": fit_name, "split": "test", "reward": r,
                      "clinician": v["clinician"], "wis": v["wis"], "diff": v["diff"], "ci_lo": v["ci"][0], "ci_hi": v["ci"][1],
                      "ess_frac": d["ess_frac"], "frac_at_lo": d["frac_at_lo"], "frac_at_hi": d["frac_at_hi"],
                      "clip_lo": d["clip_lo"], "clip_hi": d["clip_hi"], "seed": 42} for r, v in res.items()]
        print(key, out["pi_clin"][key], flush=True)

track.ledger_append(rows)
(track.ROOT / "runs" / f"{TAG}_summary.json").write_text(json.dumps(out, indent=1))

print(f"\n{'policy':13s} {'pi_clin':18s} {'cd_total':>9s} {'diff':>7s} {'95% CI':>16s} {'surv%':>6s} {'ESS/N':>6s} {'at lo':>6s} {'at hi':>6s} {'clip':>14s}")
for k, v in out["wis"].items():
    name, key = k.split("|"); d = v["diagnostics"]; c = v["cd_total"]
    print(f"{name:13s} {key:18s} {c['wis']:9.2f} {c['diff']:7.2f} [{c['ci'][0]:6.2f},{c['ci'][1]:6.2f}] {100 * (1 + v['terminal']['wis'] / 20):6.1f} "
          f"{d['ess_frac']:6.3f} {d['frac_at_lo']:6.2f} {d['frac_at_hi']:6.2f} [{d['clip_lo']:.3f},{d['clip_hi']:.2f}]")
print(f"clinician observed: cd_total {out['wis'][k]['cd_total']['clinician']:.2f}, survival {100 * (1 + out['wis'][k]['terminal']['clinician'] / 20):.1f}%")
