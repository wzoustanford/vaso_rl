"""Run a batch of experiments one after another on the laptop GPU and keep the progress page's files up to date.

    ../venv/bin/python scripts/run_grid.py --tab grid_seed42 [--kinds ar,clin] [--wait-pid PID]

Resumable: an experiment with a result.json is skipped. Each batch has its own folder runs/<tab>/ (one page tab).
"""
import argparse
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vaso import behaviour, data, track, train, wis
from vaso.irl import ar
from vaso.model import CausalTransformer

SEED = 42
LAMBDAS = (0.25, 0.5, 1.0, 2.0, 4.0)
METHODS = {"ar": "Autoregressive", "maxent": "MaxEnt IRL", "gcl": "GCL", "iqlearn": "IQ-Learn"}
CLIN_KINDS = {"linear": "linear on state", "dnn": "DNN on state", "transformer": "transformer"}
CLIN_FITS = {"train": "eICU/MIMIC train", "val": "UPMC validation", "both": "train + validation"}
PI_MODEL = {"surrogate": "classifier fit to greedy actions (legacy)", "softmax": "softmax over Q", "eps": "greedy with 1% uniform"}
# How policies are evaluated, per plan: clinician models used (None = every clin_* run), policy probabilities, clip percentiles.
EVAL_DEFAULT = {"clins": None, "variants": list(PI_MODEL), "clip": (0.5, 99.5)}
EVAL = dict(EVAL_DEFAULT)                                     # set in main() from PLAN_EVAL
W4, W32 = dict(width=4, layers=2, ff=4, heads=2), dict(width=32, layers=2, ff=32, heads=2)
Q_V2 = {"model_args": W32, "tau": 0.5, "lr": 0.01}            # stage-2 settings of the revamped grid (user, 2026-12-04)
# Extra clinician models for the revamped grid (user, 2026-12-04): fit on all UPMC validation patients, fixed epochs;
# the default stays clin_transformer_val (width 32, 30 epochs).
CLIN_V2_EXTRA = [("w32_e100", W32, 100), ("w4_e100", W4, 100), ("w4_e500", W4, 500)]


def plan(demos: str) -> list[dict]:
    """The queue, in running order. `demos`: "survivors" or "all" (demonstrations for the reward models)."""
    g1 = f"Stage 1: reward and policy models ({demos} as demonstrations)"
    q = [{"name": "s1_ar", "label": f"Autoregressive, {demos}", "group": g1, "kind": "ar", "demos": demos, "max_epochs": 300}]
    if demos == "survivors":
        q.append({"name": "s1_ar_all", "label": "Autoregressive, all patients (check)", "group": g1, "kind": "ar", "demos": "all", "max_epochs": 300})
    for k, kl in CLIN_KINDS.items():
        for f, fl in CLIN_FITS.items():
            q.append({"name": f"clin_{k}_{f}", "label": f"{kl}, fit on {fl}", "group": "Clinician policy options (for WIS)", "kind": "clin",
                      "model": k, "fit": f, "max_epochs": 0 if k == "linear" else 300, "est_seconds": 5 if k == "linear" else 90})
    for m in ("maxent", "gcl", "iqlearn"):
        q.append({"name": f"s1_{m}", "label": f"{METHODS[m]}, {demos}", "group": g1, "kind": m, "demos": demos, "max_epochs": 300, "est_seconds": 600})
    for r, rl in (("cd", "clinician-designed"), ("terminal", "terminal only"), ("cd_total", "clinician-designed + terminal")):
        q.append({"name": f"s2_ref_{r}", "label": f"Q-learning on {rl}", "group": "Stage 2: reference rows", "kind": "q", "reward": r, "max_epochs": 100})
    for m, ml in METHODS.items():
        g = f"Stage 2: {ml} reward"
        q.append({"name": f"s2_{m}_aux", "label": "auxiliary only", "group": g, "kind": "q", "reward": "aux", "aux_from": f"s1_{m}", "max_epochs": 100})
        for lam in LAMBDAS:
            q.append({"name": f"s2_{m}_lam{lam:g}", "label": f"auxiliary + {lam:g} x terminal", "group": g, "kind": "q", "reward": "aux+terminal",
                      "aux_from": f"s1_{m}", "lam": lam, "max_epochs": 100})
        q.append({"name": f"s2_{m}_finetune", "label": "auxiliary, then fine-tune on terminal", "group": g, "kind": "q", "reward": "terminal",
                  "aux_from": f"s1_{m}", "init_from": f"s2_{m}_aux", "max_epochs": 50})
    if demos == "survivors":
        for w in (32, 64, 128):
            for l in (1, 2, 4):
                for d in (0.1, 0.3):
                    q.append({"name": f"size_w{w}_l{l}_d{d:g}", "label": f"width {w}, {l} layers, dropout {d:g}", "group": "Model sizing sweep (autoregressive, held-out log-likelihood)",
                              "kind": "sizing", "demos": demos, "max_epochs": 300, "sizing": True, "model_args": {"width": w, "layers": l, "ff": 2 * w, "dropout": d}})
    return q


CQL_ALPHAS = (0.01, 0.1, 1.0, 10.0)
CQL_BASES = [("s2_ref_cd", "clinician-designed", {"reward": "cd"}),
             ("s2_ref_terminal", "terminal only", {"reward": "terminal"}),
             ("s2_ref_cd_total", "clinician-designed + terminal", {"reward": "cd_total"}),
             ("s2_ar_aux", "autoregressive auxiliary only", {"reward": "aux", "aux_from": "s1_ar"}),
             ("s2_ar_lam1", "autoregressive auxiliary + 1 x terminal", {"reward": "aux+terminal", "aux_from": "s1_ar", "lam": 1.0}),
             ("s2_gcl_aux", "GCL auxiliary only", {"reward": "aux", "aux_from": "s1_gcl"}),
             ("s2_iqlearn_aux", "IQ-Learn auxiliary only", {"reward": "aux", "aux_from": "s1_iqlearn"})]


def plan_cql(demos: str) -> list[dict]:
    """Stage 2 with the conservative loss of CQL at several weights. The alpha = 0 rows are the finished runs of the
    one-seed grid, linked into this tab's folder; nothing is retrained for them."""
    q = []
    for base, label, r in CQL_BASES:
        g = f"Stage 2 reward: {label}"
        q.append({"name": base, "label": "no conservative loss (alpha 0; from the one-seed grid)", "group": g, "kind": "q", "max_epochs": 100, "alpha": 0.0, **r})
        for al in CQL_ALPHAS:
            q.append({"name": f"{base}_cql{al:g}", "label": f"conservative loss, alpha {al:g}", "group": g, "kind": "q", "max_epochs": 100, "alpha": al, **r})
    return q


# The conservative loss (CQL) for every stage-2 row of the paper's main table (lambda as chosen on validation without it).
CQL_MAIN_BASES = CQL_BASES + [("s2_maxent_aux", "MaxEnt auxiliary only", {"reward": "aux", "aux_from": "s1_maxent"}),
                              ("s2_maxent_lam2", "MaxEnt auxiliary + 2 x terminal", {"reward": "aux+terminal", "aux_from": "s1_maxent", "lam": 2.0}),
                              ("s2_gcl_lam2", "GCL auxiliary + 2 x terminal", {"reward": "aux+terminal", "aux_from": "s1_gcl", "lam": 2.0}),
                              ("s2_iqlearn_lam4", "IQ-Learn auxiliary + 4 x terminal", {"reward": "aux+terminal", "aux_from": "s1_iqlearn", "lam": 4.0})]


def plan_cql_main(demos: str) -> list[dict]:
    """As plan_cql, for all eleven stage-2 rows of the main table. Finished runs of the grid (alpha 0) and of the
    first CQL tab are linked into this tab's folder; only the four new rewards are trained."""
    return [{"name": base if al == 0 else f"{base}_cql{al:g}", "label": "no conservative loss (alpha 0; from the one-seed grid)" if al == 0 else f"conservative loss, alpha {al:g}",
             "group": f"Stage 2 reward: {label}", "kind": "q", "max_epochs": 100, "alpha": float(al), **r}
            for base, label, r in CQL_MAIN_BASES for al in (0,) + CQL_ALPHAS]


def plan_grid_v2(demos: str) -> list[dict]:
    """Revamped grid (user, 2026-12-04): reward models and imitation at width 4, one clinician model (a width-32
    transformer fit on UPMC validation), stage 2 with a width-32 transformer, target update rate 0.5, learning rate 0.01.
    Every model at most 500 epochs (user, 2026-12-04): Q-learning and the fine-tuned arm run all 500. No training data
    is held out (user, 2026-12-04): imitation and reward models train on all training-cohort demonstrations and stop early
    on UPMC validation (survivors for survivor-trained models; patience 20, best epoch restored). The clinician model is
    fit on all UPMC validation patients, so it cannot stop on them: it trains a fixed 30 epochs (earlier fits of this kind
    stopped improving after 17 to 36 epochs; assistant's choice, open to change). No sizing sweep."""
    q = []
    for s in plan(demos):
        if s["kind"] in ("ar", "maxent", "gcl", "iqlearn"):
            q.append({**s, "model_args": W4, "label": s["label"] + ", width 4", "max_epochs": 500, "early_stop": "val"})
        elif s["kind"] == "clin" and s["name"] == "clin_transformer_val":
            q.append({**s, "model_args": W32, "label": s["label"] + ", width 32, 30 epochs", "max_epochs": 30, "early_stop": "none"})
            for tag, args, ep in CLIN_V2_EXTRA:                   # alternatives offered in the page's clinician-policy menu
                q.append({**s, "name": f"clin_transformer_val_{tag}", "model_args": args, "max_epochs": ep, "early_stop": "none",
                          "label": s["label"] + f", width {args['width']}, {ep} epochs"})
        elif s["kind"] == "q":
            q.append({**s, **Q_V2, "max_epochs": 500})
    return q


CQL_V2_FROM = "grid_v2_seed42"                                # the grid tab whose lambdas and alpha-0 runs the penalty tab uses


def plan_cql_v2(demos: str) -> list[dict]:
    """The conservative loss of CQL on the revamped grid: every stage-2 reward of its main table (lambda as chosen there),
    alpha in CQL_ALPHAS, chosen on validation. The alpha = 0 runs, the stage-1 models and the clinician model are linked
    from runs/grid_v2_seed42."""
    table = json.loads((track.ROOT / "runs" / CQL_V2_FROM / "table.json").read_text())
    chosen = {m: next(r["name"] for r in table["rows"] if r["name"].startswith(f"s2_{m}_lam") and r.get("selected")
                      and r["pi_clin"] == "clin_transformer_val") for m in METHODS}          # the main table's clinician model
    grid = {s["name"]: s for s in plan_grid_v2(demos)}
    bases = ["s2_ref_cd", "s2_ref_terminal", "s2_ref_cd_total"] + [n for m in METHODS for n in (f"s2_{m}_aux", chosen[m])]
    q = []
    for base in bases:
        b = {k: v for k, v in grid[base].items() if k not in ("name", "label", "group")}
        g = f"Stage 2 reward: {grid[base]['label']} ({base})"
        q.append({**b, "name": base, "label": "no conservative loss (alpha 0; from the revamped grid)", "group": g, "alpha": 0.0})
        q += [{**b, "name": f"{base}_cql{al:g}", "label": f"conservative loss, alpha {al:g}", "group": g, "alpha": al} for al in CQL_ALPHAS]
    return q


PLANS = {"grid": plan, "cql": plan_cql, "cql_main": plan_cql_main, "grid_v2": plan_grid_v2, "cql_v2": plan_cql_v2}
V2_EVAL = {"clins": ["clin_transformer_val"] + [f"clin_transformer_val_{tag}" for tag, _, _ in CLIN_V2_EXTRA], "variants": ["softmax"], "clip": (0.25, 99.75)}
PLAN_EVAL = {"grid_v2": V2_EVAL, "cql_v2": V2_EVAL}
DESCRIPTIONS = {"grid_v2": "Revamped grid, seed {seed}: reward models and imitation at width 4 (survivors as demonstrations), clinician model = width-32 transformer fit on UPMC validation, "
                            "stage 2 = width-32 transformer, target update rate 0.5, learning rate 0.01, 500 epochs; WIS with softmax over Q, clip 0.25 / 99.75 on validation and test; lambda chosen on validation.",
                "cql_v2": "Conservative Q-learning (CQL) on the revamped grid: every stage-2 reward of its main table, alpha from 0.01 to 10, chosen on validation (clip 0.25 / 99.75). Seed {seed}.",
                "grid": "Train on eICU + MIMIC-IV, evaluate on UPMC. Seed {seed}. Demonstrations for the reward models: {demos}. Laptop GPU.",
                "cql_main": "The conservative loss of CQL for every stage-2 row of the paper's main table: eleven rewards, alpha from 0 to 10. "
                            "Alpha marked 'chosen on validation' has the highest validation WIS estimate of survival among the four CQL runs of a reward "
                            "(same rule as for lambda). Seed {seed}; reward models, clinician policies and earlier runs are reused.",
                "cql": "Does the conservative loss of CQL bring ESS/N back? Stage-2 Q-learning with conservative-loss weight alpha from 0 to 10, on seven rewards. "
                       "Same data, seed {seed} and architecture as the one-seed grid; reward models and clinician policies are reused from it."}


class Ctx:
    def __init__(self, tab_dir):
        self.dir, self.device = tab_dir, train.pick_device()
        self.train, self.val, self.test = data.load(os.path.expanduser("~/Downloads/sample_data_oviss.csv"),
                                                    os.path.expanduser("~/Downloads/oviss_sample_upmc.csv"))
        self.splits = {"train": self.train, "val": self.val, "test": self.test}

    def demos(self, which):
        return self.train.subset(~self.train.died) if which == "survivors" else self.train

    def val_demos(self, which):
        """The same selection on UPMC validation: the early-stopping set of the revamped grid (no training data held out)."""
        return self.val.subset(~self.val.died) if which == "survivors" else self.val

    def fit_and_stop(self, spec):
        """(fitting data, early-stopping data): all demonstrations and UPMC validation when spec["early_stop"] is "val";
        otherwise the earlier tabs' rule, 10% of the demonstrations held out."""
        if spec.get("early_stop") == "val":
            return self.demos(spec["demos"]), self.val_demos(spec["demos"])
        return data.split_off(self.demos(spec["demos"]), 0.1, SEED)

    def load(self, exp, name):
        return np.load(self.dir / exp / name)


class Run(track.Run):
    """A track.Run inside the tab's folder."""
    def __init__(self, tab_dir, name, config):
        self.name, self.dir = name, tab_dir / name
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in ("metrics.jsonl", "error.txt"):
            (self.dir / old).unlink(missing_ok=True)
        (self.dir / "config.json").write_text(json.dumps({**config, "commit": track.commit(), "started": time.time()}, indent=1))


# ---------------------------------------------------------------- experiment kinds
def run_ar(ctx, spec, run):
    torch.manual_seed(SEED)
    model = CausalTransformer(**spec.get("model_args", {}))
    inner, held = ctx.fit_and_stop(spec)
    info = train.fit(model, ar.loss, inner, held, device=ctx.device, seed=SEED, epochs=spec["max_epochs"], run=run)
    info["parameters"] = sum(p.numel() for p in model.parameters())
    if spec.get("sizing"):
        info["summary"] = f"{info['parameters']:,} parameters"
        return info
    torch.save(model.state_dict(), run.dir / "model.pt")
    for name, split in ctx.splits.items():
        lp = ar.log_policy(model, split, ctx.device)
        np.save(run.dir / f"logp_{name}.npy", lp.astype(np.float32))
        np.save(run.dir / f"aux_{name}.npy", ar.auxiliary_reward(lp, split))
    lp, te = np.load(run.dir / "logp_test.npy"), ctx.test
    prev = np.concatenate([np.zeros((len(te), 1), int), te.actions[:, :-1]], 1)
    later = te.mask.copy(); later[:, 0] = False
    change, hit = later & (te.actions != prev), lp.argmax(-1) == te.actions
    info.update(test_accuracy=float(hit[te.mask].mean()), test_accuracy_change_steps=float(hit[change].mean()),
                repeat_last_accuracy=float((prev == te.actions)[later].mean()), change_step_share=float(change.sum() / later.sum()),
                test_mean_log_prob=float(ar.taken(lp, te)[te.mask].mean()))
    info["summary"] = (f"test accuracy {info['test_accuracy']:.3f} (repeat-last {info['repeat_last_accuracy']:.3f}); "
                       f"on steps where the action changes {info['test_accuracy_change_steps']:.3f}")
    return info


def run_clin(ctx, spec, run):
    fit = {"train": ctx.train, "val": ctx.val, "both": data.merge(ctx.train, ctx.val)}[spec["fit"]]
    t0 = time.time()
    if spec["model"] == "linear":
        policy, info = behaviour.fit_linear(fit)
    elif spec.get("early_stop") == "none":                   # every fitting patient used, a fixed number of epochs
        policy, info = behaviour.fit_network(spec["model"], fit, ctx.device, run=run, hold_out=False, epochs=spec["max_epochs"], **spec.get("model_args", {}))
    else:
        policy, info = behaviour.fit_network(spec["model"], fit, ctx.device, run=run, **spec.get("model_args", {}))
    for name in ("val", "test"):
        np.save(run.dir / f"p_{name}.npy", ar.taken(policy(ctx.splits[name]), ctx.splits[name]))
    p = np.load(run.dir / "p_test.npy")[ctx.test.mask]
    info.update(seconds=time.time() - t0, test_mean_log_prob=float(np.log(p + 1e-12).mean()))
    info["summary"] = f"test log-likelihood per step {info['test_mean_log_prob']:.3f}"
    return info


def run_reward_model(ctx, spec, run):
    import importlib
    return importlib.import_module(f"vaso.irl.{spec['kind']}").run(ctx, spec, run, SEED)


def run_q(ctx, spec, run):
    from vaso import qlearn
    return qlearn.run(ctx, spec, run, SEED)


KINDS = {"ar": run_ar, "sizing": run_ar, "clin": run_clin, "maxent": run_reward_model, "gcl": run_reward_model, "iqlearn": run_reward_model, "q": run_q}


def atomic_write(path, text):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------- evaluation and the page's table
def model_probs(ctx, spec, d, split, variant):
    """Probability the evaluated policy gives to the clinician's action at each step of `split`: (N, L)."""
    s = ctx.splits[split]
    if spec["kind"] == "ar":
        return np.exp(ar.taken(np.load(d / f"logp_{split}.npy"), s))
    q = np.load(d / f"q_{split}.npy").astype(np.float64)
    if variant == "softmax":
        p = np.exp(q - q.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    elif variant == "eps":
        p = np.full(q.shape, 0.01 / q.shape[-1]); np.put_along_axis(p, q.argmax(-1)[..., None], 0.99 + 0.01 / q.shape[-1], axis=-1)
    else:                                                    # legacy: linear classifier on the state, fit to the greedy actions on train
        tr = ctx.train
        clf = LogisticRegression(max_iter=1000, random_state=42).fit(tr.states[tr.mask], np.load(d / "q_train.npy").argmax(-1)[tr.mask])
        p = np.full(q.shape, 1e-10)
        p[..., clf.classes_] = clf.predict_proba(s.states.reshape(-1, s.states.shape[-1])).reshape(*s.mask.shape, -1)
        p /= p.sum(-1, keepdims=True)
    return ar.taken(p, s)


def evaluate(ctx, spec):
    """WIS for one finished policy under every clinician-policy option; cached in <experiment>/eval.json."""
    d = ctx.dir / spec["name"]
    cache = json.loads((d / "eval.json").read_text()) if (d / "eval.json").exists() else {}
    clins = [e.name for e in sorted(ctx.dir.glob("clin_*")) if (e / "result.json").exists() and (EVAL["clins"] is None or e.name in EVAL["clins"])]
    variants = ["own"] if spec["kind"] == "ar" else EVAL["variants"]
    aux_dir = d if spec["kind"] == "ar" else ctx.dir / spec["aux_from"] if spec.get("aux_from") else None
    for split in ("test", "val"):
        s = ctx.splits[split]
        rewards = {k: s.rewards[k] for k in ("cd", "terminal", "cd_total")}
        if aux_dir is not None:
            rewards["aux"] = np.load(aux_dir / f"aux_{split}.npy")
        for v in variants:
            todo = [c for c in clins if f"{split}|{c}|{v}" not in cache]
            if not todo:
                continue
            pm = model_probs(ctx, spec, d, split, v)
            for c in todo:
                cache[f"{split}|{c}|{v}"] = wis.evaluate(pm, np.load(ctx.dir / c / f"p_{split}.npy"), s.mask, rewards, clip_pct=EVAL["clip"],
                                                         n_boot=1000 if split == "test" else 100)
    atomic_write(d / "eval.json", json.dumps(cache))
    return cache


def write_table(ctx, specs, own):
    """Rebuild the page's table from every finished policy. `own`: names this runner evaluates itself (None = all);
    other runners' policies are read from their cached eval.json."""
    te = ctx.test
    cols = [{"key": "aux", "label": "Auxiliary", "help": "Sum of the auxiliary reward this policy was trained with"},
            {"key": "cd", "label": "Clinician-designed", "help": "Dense clinician-designed reward, without the terminal reward"},
            {"key": "survival", "label": "Survival %", "help": "From the terminal reward: 100 x (1 + V / 20)", "digits": 1},
            {"key": "cd_total", "label": "CD + terminal", "help": "Clinician-designed reward with the terminal reward (-20 at death)"}]
    rows, ledger = [], []
    for spec in specs:
        d = ctx.dir / spec["name"]
        if spec["kind"] not in ("ar", "q") or spec.get("sizing") or not (d / "result.json").exists():
            continue
        try:
            if own is None or spec["name"] in own:
                cache = evaluate(ctx, spec)
            elif (d / "eval.json").exists():
                cache = json.loads((d / "eval.json").read_text())
            else:
                continue
        except Exception:
            (d / "eval_error.txt").write_text(traceback.format_exc())
            continue
        for key, res in cache.items():
            split, clin, variant = key.split("|")
            diag = res["diagnostics"]
            if split == "test":
                ledger += [{"tab": ctx.dir.name, "run": spec["name"], "pi_clin": clin, "pi_model": variant, "split": split, "reward": r, **{k: v[k] for k in ("clinician", "wis", "diff")},
                            "ci_lo": v["ci"][0], "ci_hi": v["ci"][1], "ess_frac": diag["ess_frac"], "clip_lo": diag["clip_lo"], "clip_hi": diag["clip_hi"], "seed": SEED}
                           for r, v in res.items() if r != "diagnostics"]
                values = {k: res[k] for k in ("aux", "cd", "cd_total") if k in res}
                t = res["terminal"]
                values["survival"] = {"wis": 100 * (1 + t["wis"] / 20), "diff": 5 * t["diff"], "ci": [5 * t["ci"][0], 5 * t["ci"][1]]}
                trained = "demonstrations only" if spec["kind"] == "ar" else spec["reward"] + (f" (lambda {spec['lam']:g})" if "lam" in spec else "") + (
                    f", alpha {spec['alpha']:g}" if "alpha" in spec else "")
                group = "Direct policies (no stage 2)" if spec["kind"] == "ar" else spec["group"]
                rows.append({"name": spec["name"], "label": spec["label"], "group": group, "trained_on": trained, "values": values,
                             "pi_clin": clin, "pi_model": None if variant == "own" else variant, "ess_frac": diag["ess_frac"],
                             "frac_at_lo": diag["frac_at_lo"], "frac_at_hi": diag["frac_at_hi"],
                             "val_terminal": cache.get(f"val|{clin}|{variant}", {}).get("terminal", {}).get("wis")})
    cql = any("alpha" in s for s in specs)
    for m in ([] if cql else METHODS):                       # lambda chosen on the validation half, per setting
        for key in {(r["pi_clin"], r["pi_model"]) for r in rows}:
            lam = [r for r in rows if r["name"].startswith(f"s2_{m}_lam") and (r["pi_clin"], r["pi_model"]) == key and r["val_terminal"] is not None]
            if lam:
                max(lam, key=lambda r: r["val_terminal"])["selected"] = True
    for base in ({s["name"] for s in specs if s.get("alpha") == 0} if cql else ()):     # alpha chosen the same way, among the CQL runs (alpha > 0) of a reward
        for key in {(r["pi_clin"], r["pi_model"]) for r in rows}:
            pen = [r for r in rows if r["name"].startswith(base + "_cql") and (r["pi_clin"], r["pi_model"]) == key and r["val_terminal"] is not None]
            if pen:
                max(pen, key=lambda r: r["val_terminal"])["selected"] = True
    clin_values = sorted({r["pi_clin"] for r in rows})
    table = {"columns": cols, "rows": rows,
             "clinician": {"cd": float(te.rewards["cd"].sum(1).mean()), "cd_total": float(te.rewards["cd_total"].sum(1).mean()), "survival": 100 * float(1 - te.died.mean())},
             "settings": {"pi_clin": {"label": "Clinician policy", "values": clin_values, "default": "clin_transformer_val" if "clin_transformer_val" in clin_values else (clin_values or [""])[0]},
                          "pi_model": {"label": "pi_model in the WIS ratio, for Q-learning rows", "values": EVAL["variants"], "default": "softmax"}},
             "clip": "{:g}/{:g}".format(*EVAL["clip"]),
             "footnote": "One seed. " + ("Alpha" if cql else "Lambda") + " is chosen by validation WIS on the terminal reward at clip {:g} / {:g}.".format(*EVAL["clip"])}
    atomic_write(ctx.dir / "table.json", json.dumps(table))
    if ledger:
        atomic_write(ctx.dir / "ledger_rows.json", json.dumps(ledger))


def pid_alive(pid_file) -> bool:
    try:
        os.kill(int(pid_file.read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tab", default="grid_seed42")
    ap.add_argument("--title", default="One-seed grid")
    ap.add_argument("--demos", default="survivors")
    ap.add_argument("--plan", default="grid", choices=list(PLANS))
    ap.add_argument("--kinds", default="", help="comma list; empty = all")
    ap.add_argument("--names", default="", help="regular expression on experiment names; empty = all")
    ap.add_argument("--wait-pid", type=int)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--table-only", action="store_true", help="rebuild the page's table from every finished run, train nothing")
    a = ap.parse_args()
    EVAL.update(PLAN_EVAL.get(a.plan, EVAL_DEFAULT))
    tab_dir = track.ROOT / "runs" / a.tab
    tab_dir.mkdir(parents=True, exist_ok=True)
    specs = PLANS[a.plan](a.demos)
    old = json.loads((tab_dir / "tab.json").read_text()) if (tab_dir / "tab.json").exists() else {}
    atomic_write(tab_dir / "tab.json", json.dumps({                 # atomic: parallel runners read it while others write it
        "title": a.title, "created": old.get("created", time.time()), "experiments": specs,
        "description": DESCRIPTIONS[a.plan].format(seed=SEED, demos=a.demos)}, indent=1))
    if a.plan_only:
        return
    while a.wait_pid:
        try:
            os.kill(a.wait_pid, 0); time.sleep(5)
        except OSError:
            break
    while a.kinds == "sizing":                               # the sizing sweep yields the GPU to other tabs' runners
        others = [f for f in (track.ROOT / "runs").glob("*/runner.*.pid") if f.parent != tab_dir]
        if not any(pid_alive(f) for f in others):
            break
        time.sleep(60)
    pid_file = tab_dir / f"runner.{os.getpid()}.pid"
    pid_file.write_text(str(os.getpid()))
    ctx = Ctx(tab_dir)
    if a.table_only:
        write_table(ctx, specs, None)
        pid_file.unlink(missing_ok=True)
        return
    kinds = set(a.kinds.split(",")) if a.kinds else set(KINDS)
    mine = [s for s in specs if s["kind"] in kinds and re.search(a.names, s["name"])]
    own = {s["name"] for s in mine}
    for spec in mine:
        d = tab_dir / spec["name"]
        if (d / "result.json").exists():
            continue
        run = Run(tab_dir, spec["name"], spec)
        try:
            info = KINDS[spec["kind"]](ctx, spec, run)
            (d / "result.json").write_text(json.dumps(info, indent=1))
        except Exception:
            (d / "error.txt").write_text(traceback.format_exc())
        try:
            write_table(ctx, specs, own)
        except Exception:
            (tab_dir / "table_error.txt").write_text(traceback.format_exc())
    pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
