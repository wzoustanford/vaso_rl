"""Two small architectures (user, 2026-12-03): Q-learning on CD + terminal, and autoregressive imitation as a policy.

    ../venv/bin/python scripts/small_arch.py --arch w32 --kind q          arch: w32 | w16     kind: q | ar
    ../venv/bin/python scripts/small_arch.py --arch w16 --kind ar --smoke  one epoch, 64 patients, temporary folder, no ledger
    ../venv/bin/python scripts/small_arch.py --tab small_arch2_seed42 --arch w32 --kind q    second tab (see PLANS)

w<n>: width n, 2 layers, feed-forward n, 2 heads (n = 32, 16, 8, 4).
Fifth tab (user, 2026-12-04): Q-learning at widths 32 and 16, target update rate 0.5, learning rate 0.01 and 0.005,
500 epochs from scratch; everything else as in the first tab. Added the same day: width 16 at learning rate 0.001.
Fourth tab, continued (user, 2026-12-03): the six runs of the fourth tab continue from their epoch-100 weights for
another 400 epochs (to epoch 500), in runs/small_arch4_cont_seed42; Adam starts afresh at epoch 101.
Fourth tab (user, 2026-12-03): Q-learning at width 32 with target update rate {0.5, 0.1, 0.01} x learning rate
{1e-3, 1e-4}, everything else as in the first tab (--tau, --lr select the run).
Third tab (user, 2026-12-03): Q-learning with the earlier papers' per-step network (vaso.model.TransitionMLP) for 200
epochs, evaluated also as those papers did: clinician model = logistic regression on the state fit to the training
cohort, policy = logistic regression on the state fit to the greedy actions on the training cohort, clip 0.1/99.9.
Second tab (user, 2026-12-03): the two Q-learning runs continue from the first tab's final weights for another 100
epochs (epochs 101-200; the optimizer state was not saved, so Adam starts afresh), and imitation at widths 8 and 4.
q:  double Q-learning as in vaso/qlearn.py (gamma 0.95, batch 32, lr 1e-3, 100 epochs, no penalty) on the
    clinician-designed + terminal reward, all training patients.
ar: autoregressive imitation of training-cohort survivors (vaso/irl/ar.py), 10% held out for early stopping (patience 20,
    at most 300 epochs); the model itself is the policy.
At epoch 1 and every 10 epochs: loss, Q-values (or log-likelihood) and agreement on the training cohort, UPMC validation
and UPMC test; WIS on validation and test for the terminal, CD and CD + terminal rewards (clinician model
clin_transformer_val, policy = softmax over Q or the model's own softmax, clip 2.5/97.5, 100 resamples). At the end:
the same with 1,000 resamples, result.json, and the ledger. Page: scripts/arch_dashboard.py (port 8791).
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid as G
from vaso import data, qlearn, track, train, wis
from vaso.data import Split
from vaso.irl import ar
from sklearn.linear_model import LogisticRegression
from vaso.model import CausalTransformer, TransitionMLP

ARCHS = {**{f"w{n}": dict(width=n, layers=2, ff=n, heads=2) for n in (32, 16, 8, 4)}, "dnn": dict(network=TransitionMLP)}
LEGACY = ("clin_linear_train", (0.1, 99.9))                     # the earlier papers' evaluation (third tab)
KINDS = {"q": "Q-learning on CD + terminal", "ar": "Autoregressive imitation, survivors"}
PLANS = {"small_arch_seed42": ("Small architectures", [("q", "w32"), ("q", "w16"), ("ar", "w32"), ("ar", "w16")]),
         "small_arch2_seed42": ("Q-learning to 200 epochs; imitation at widths 8 and 4", [("q", "w32"), ("q", "w16"), ("ar", "w8"), ("ar", "w4")]),
         "small_arch3_seed42": ("Per-step network of the earlier papers", [("q", "dnn")]),
         "small_arch4_seed42": ("Target update rate and learning rate, width 32",
                                [("q", "w32", {"tau": t, "lr": l}) for t in (0.5, 0.1, 0.01) for l in (1e-3, 1e-4)]),
         "small_arch4_cont_seed42": ("Target update rate and learning rate, width 32, to epoch 500",
                                     [("q", "w32", {"tau": t, "lr": l}) for t in (0.5, 0.1, 0.01) for l in (1e-3, 1e-4)]),
         "small_arch5_seed42": ("Learning rates 0.01 and 0.005, widths 32 and 16",
                                [("q", w, {"tau": 0.5, "lr": l}) for w in ("w32", "w16") for l in (0.01, 0.005)] + [("q", "w16", {"tau": 0.5, "lr": 0.001})])}
CONTINUES = {"small_arch2_seed42": ("small_arch_seed42", 100),       # Q-learning runs of this tab continue those of that tab,
             "small_arch4_cont_seed42": ("small_arch4_seed42", 400)}  # for this many more epochs
CLIN, CLIP, EVERY, REWARDS = "clin_transformer_val", (2.5, 97.5), 10, ("terminal", "cd", "cd_total")
ap = argparse.ArgumentParser()
ap.add_argument("--arch", required=True, choices=list(ARCHS))
ap.add_argument("--kind", required=True, choices=list(KINDS))
ap.add_argument("--tab", default="small_arch_seed42", choices=list(PLANS))
ap.add_argument("--tau", type=float)
ap.add_argument("--lr", type=float)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
tab = Path(tempfile.mkdtemp(prefix="smoke_small_arch_")) if a.smoke else track.ROOT / "runs" / a.tab
title, plan = PLANS[a.tab]
suffix = lambda extra: "".join(f"_{key}{val:g}" for key, val in extra.items())       # e.g. _tau0.1_lr0.0001
specs = [{"name": f"{k}_{w}" + suffix(x[0] if x else {}), "label": f"{KINDS[k]}, {w}" + "".join(f", {key} {val:g}" for key, val in (x[0] if x else {}).items()),
          "group": KINDS[k], "kind": k, "arch": w, "max_epochs": 100 if k == "q" else 300, **(x[0] if x else {})} for k, w, *x in plan]
for s in specs:
    if a.tab == "small_arch5_seed42":
        s.update(max_epochs=500)
    if a.tab == "small_arch3_seed42":
        s.update(max_epochs=200, legacy_eval=True, arch_label="per-step MLP [state, one-hot action] -> 128 -> 128 -> 64 -> 1")
    if s["kind"] == "q" and a.tab in CONTINUES:
        parent_tab, extra = CONTINUES[a.tab]
        s.update(continue_from=f"{parent_tab}/{s['name']}", max_epochs=extra, label=s["label"] + f", continued for {extra} more epochs")
tab.mkdir(parents=True, exist_ok=True)
if not (tab / "tab.json").exists():
    (tab / "tab.json").write_text(json.dumps({"title": title, "created": time.time(), "experiments": specs,
        "description": f"{title}. Charts: http://127.0.0.1:8791"}, indent=1))
spec = next(s for s in specs if s["name"] == f"{a.kind}_{a.arch}" + suffix({k: v for k, v in (("tau", a.tau), ("lr", a.lr)) if v is not None}))
ctx = G.Ctx(tab)
p_clin = {s: np.load(track.ROOT / "runs" / "grid_seed42" / CLIN / f"p_{s}.npy") for s in ("val", "test")}
p_clin_legacy = {s: np.load(track.ROOT / "runs" / "grid_seed42" / LEGACY[0] / f"p_{s}.npy") for s in ("val", "test")}

# ---- the model, its training data and loss, and how it gives probabilities to the clinician's actions
torch.manual_seed(G.SEED)
if a.kind == "q":
    model, loss_fn = qlearn.DoubleQ(alpha=0.0, tau=spec.get("tau", qlearn.TAU), **ARCHS[spec["arch"]]), qlearn.loss
    as_fit = lambda s: Split(s.patient_ids, s.states, s.actions, s.mask, s.died, {"reward": s.rewards["cd_total"]})
    fit_data, held, lr, batch = as_fit(ctx.train), None, spec.get("lr", qlearn.LR), qlearn.BATCH
else:
    model, loss_fn, as_fit = CausalTransformer(**ARCHS[spec["arch"]]), ar.loss, (lambda s: s)
    (fit_data, held), lr, batch = data.split_off(ctx.demos("survivors"), 0.1, G.SEED), 1e-3, 64
OFFSET = 0                                                        # epochs already trained (continued runs)
if spec.get("continue_from"):
    parent = track.ROOT / "runs" / spec["continue_from"]
    model.load_state_dict(torch.load(parent / "model.pt"))           # Q-networks and target networks
    OFFSET = json.loads((parent / "result.json").read_text())["epochs_run"]
if a.smoke:
    fit_data = fit_data.subset(np.arange(len(fit_data)) < 64)
n_params = sum(p.numel() for p in (model.q1 if a.kind == "q" else model).parameters())
arch_name = spec.get("arch_label") or ", ".join(f"{k} {v}" for k, v in ARCHS[spec["arch"]].items())


def action_values(split):
    """(N, L, 10): Q-values, or log-probabilities for the imitation model."""
    return (qlearn.q_values(model, split, ctx.device) if a.kind == "q" else ar.log_policy(model, split, ctx.device)).astype(np.float64)


def probs_of_logged(v, split):
    """Probability the policy gives to the clinician's action, (N, L): softmax over Q, or exp(log-probability)."""
    p = np.exp(v - v.max(-1, keepdims=True))
    return ar.taken(p / p.sum(-1, keepdims=True), split)


def stats(split):
    v, m = action_values(split), split.mask
    out = {"agree": float((v.argmax(-1) == split.actions)[m].mean()),
           "logp_logged": float(np.log(probs_of_logged(v, split)[m]).mean())}   # log-likelihood of clinicians' actions
    if a.kind == "q":
        out.update(q_logged=float(ar.taken(v, split)[m].mean()), q_max=float(v.max(-1)[m].mean()))
    return out, probs_of_logged(v, split), v


def snapshot(n_boot):
    """Loss and statistics on the three cohorts, WIS on validation and test. The model is left in eval mode;
    train.fit switches it back to training mode at the start of every epoch."""
    row, clf = {}, None
    for name, s in (("train", fit_data), ("val", as_fit(ctx.val)), ("test", as_fit(ctx.test))):
        row[f"{name}_loss"] = train.mean_loss(model, loss_fn, s, ctx.device)
        st, pm, v = stats(s)
        if name == "train" and spec.get("legacy_eval"):            # the earlier papers' policy model: a classifier on the state
            greedy = v.argmax(-1)[s.mask]
            clf = (LogisticRegression(max_iter=1000, random_state=42).fit(s.states[s.mask], greedy) if len(np.unique(greedy)) > 1
                   else int(greedy[0]))                           # one greedy action everywhere: the classifier would always predict it
        row.update({f"{name}_{k}": v for k, v in st.items()})
        if name != "train":
            sp = ctx.val if name == "val" else ctx.test
            r = wis.evaluate(pm, p_clin[name], sp.mask, {k: sp.rewards[k] for k in REWARDS}, clip_pct=CLIP, n_boot=n_boot)
            t = r["terminal"]                                    # survival % = 100 (1 + V / 20): the death penalty is -20
            r["survival"] = {"wis": 100 * (1 + t["wis"] / 20), "clinician": 100 * (1 + t["clinician"] / 20),
                             "diff": 5 * t["diff"], "ci": [5 * x for x in t["ci"]]}
            row[f"{name}_wis"] = r
            if clf is not None:
                p = np.full(v.shape, 1e-10)
                if isinstance(clf, int):
                    p[..., clf] = 1.0
                else:
                    p[..., clf.classes_] = clf.predict_proba(sp.states.reshape(-1, sp.states.shape[-1])).reshape(*sp.mask.shape, -1)
                pl = ar.taken(p / p.sum(-1, keepdims=True), sp)
                r = wis.evaluate(pl, p_clin_legacy[name], sp.mask, {k: sp.rewards[k] for k in REWARDS}, clip_pct=LEGACY[1], n_boot=n_boot)
                t = r["terminal"]
                r["survival"] = {"wis": 100 * (1 + t["wis"] / 20), "clinician": 100 * (1 + t["clinician"] / 20),
                                 "diff": 5 * t["diff"], "ci": [5 * x for x in t["ci"]]}
                row[f"{name}_wis_legacy"] = r
    return row


class Run(G.Run):
    def log(self, **row):
        row["epoch"] += OFFSET
        if row["epoch"] in (1, OFFSET + 1) or row["epoch"] % EVERY == 0:
            row.update(snapshot(n_boot=100))
        super().log(**row)


pid_file = tab / f"runner.{os.getpid()}.pid"
pid_file.write_text(str(os.getpid()))
run = Run(tab, spec["name"], {**{k: v for k, v in spec.items() if k != "arch"}, "arch": arch_name, "parameters": n_params, "clip": CLIP, "clinician_model": CLIN})
info = train.fit(model, loss_fn, fit_data, held, device=ctx.device, seed=G.SEED + OFFSET, epochs=1 if a.smoke else spec["max_epochs"],
                 lr=lr, batch_size=batch, run=run)        # imitation: the best held-out weights are restored here
info.update(parameters=n_params, epoch_offset=OFFSET, epochs_total=OFFSET + info["epochs_run"], final=snapshot(n_boot=1000))
torch.save(model.state_dict(), run.dir / "model.pt")
f = info["final"]
info["summary"] = (f"{n_params:,} parameters; test agreement {f['test_agree']:.1%}; test WIS survival {f['test_wis']['survival']['diff']:+.1f} "
                   f"[{f['test_wis']['survival']['ci'][0]:+.1f}, {f['test_wis']['survival']['ci'][1]:+.1f}], CD + terminal {f['test_wis']['cd_total']['diff']:+.1f}, "
                   f"ESS/N {f['test_wis']['diagnostics']['ess_frac']:.2f}"
                   + (f"; earlier papers' evaluation: CD + terminal {f['test_wis_legacy']['cd_total']['diff']:+.1f} "
                      f"[{f['test_wis_legacy']['cd_total']['ci'][0]:+.1f}, {f['test_wis_legacy']['cd_total']['ci'][1]:+.1f}], "
                      f"ESS/N {f['test_wis_legacy']['diagnostics']['ess_frac']:.2f}" if "test_wis_legacy" in f else ""))
(run.dir / "result.json").write_text(json.dumps(info, indent=1))

# ---- ledger: one row per split and reward (not for the smoke test)
if not a.smoke:
    path = track.ROOT / "results" / "ledger.csv"
    with open(path, newline="") as fh:
        fields = csv.DictReader(fh).fieldnames
    settings = [("", CLIN, "softmax" if a.kind == "q" else "own", CLIP)] + ([("_legacy", LEGACY[0], "surrogate", LEGACY[1])] if "test_wis_legacy" in f else [])
    rows = [{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": track.commit(), "tab": tab.name, "run": spec["name"], "pi_clin": clin,
             "pi_model": pm, "split": sp, "reward": k, **{x: f[f"{sp}_wis{suf}"][k][x] for x in ("clinician", "wis", "diff")},
             "ci_lo": f[f"{sp}_wis{suf}"][k]["ci"][0], "ci_hi": f[f"{sp}_wis{suf}"][k]["ci"][1], **{x: f[f"{sp}_wis{suf}"]["diagnostics"][x] for x in
             ("ess_frac", "frac_at_lo", "frac_at_hi", "clip_lo", "clip_hi", "n_trajectories")}, "seed": G.SEED, "estimator": f"wis_version_c@clip{clip[0]:g}/{clip[1]:g}"}
            for suf, clin, pm, clip in settings for sp in ("val", "test") for k in REWARDS]
    with open(path, "a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=fields).writerows(rows)
pid_file.unlink(missing_ok=True)
print(time.strftime("%H:%M:%S"), spec["name"], info["summary"])
