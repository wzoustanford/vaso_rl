"""Write the paper's tables, the numbers quoted in its text, and the evidence files, from finished runs.

    ../venv/bin/python scripts/make_tables.py --out ~/papers/icml_irl/draft_2_ai/tables [--tab grid_seed42] [--cql cql_seed42]
    ../venv/bin/python scripts/make_tables.py --out ~/papers/icml_irl/draft_3_ai/tables --clip 2.5/97.5 --at-lo-max 1.01

Reads runs/<tab>/table.json (WIS results at clip 0.5/99.5), clip.json, the stay-length check, each run's result.json,
and runs/<cql>/table.json for the penalty check. Nothing is recomputed, so every number in the paper is a number
already on the progress page and in the ledger.

--clip takes the WIS results of another clip setting from clip.json (the page's clip selector). The lambda marked as
chosen on validation and the stay-length figures stay those of clip 0.5/99.5, as on the page. --ess-min and
--at-lo-max set the rule for marking a row as not evaluable (--at-lo-max above 1 leaves ESS/N as the only condition).

Output in --out:
  numbers.tex        one \\newcommand per number quoted in the text (macro name = \\N + the letters of the key)
  stage1.tex, main.tex, lambda.tex          table bodies used by draft 1 (kept)
  main_compact.tex, full.tex, cql.tex, cql_full.tex, clin.tex   table bodies for the two-column draft
  paper_data.json    every number with the file and field it came from (the paper's grounding sources)
  figure_data.json   the aggregate values the figures plot
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CLIN, PI_MODEL = "clin_transformer_val", "softmax"
DEGENERATE = 0.95            # share of weights at the lower clip bound at or above which a row is not evaluable
ESS_MIN = 0.1                # ESS/N below which a row is not evaluable
METHODS = [("ar", "AR"), ("maxent", "MaxEnt"), ("gcl", "GCL"), ("iqlearn", "IQ-Learn")]
LAMBDAS = (0.25, 0.5, 1, 2, 4)
ALPHAS = (0.01, 0.1, 1, 10)
CLIN_MODELS = [(f, s) for f in ("transformer", "linear", "dnn") for s in ("val", "train", "both")]
# Values typed by hand, with where they come from. They are not recomputed here.
MANUAL = {
    "nupmc": ("6,251", "plan.md, 'Facts from M0': UPMC patients (3,125 validation + 3,126 test)"),
    "survshort": ("59.5", "results/logs/length_check_grid.txt: observed survival, stays of 24 hours or less"),
    "survlong": ("50.1", "results/logs/length_check_grid.txt: observed survival, stays over 60 hours"),
}


def signed(x, d=1):
    return f"{x:+.{d}f}".replace("-", "$-$").replace("+", "$+$")


def interval(v, d=1):
    return f"{signed(v['diff'], d)} [{signed(v['ci'][0], d)}, {signed(v['ci'][1], d)}]"


def evaluable(r):
    return r["ess_frac"] >= ESS_MIN and r["frac_at_lo"] < DEGENERATE


def at_clip(table, clip_file, label):
    """Replace each row's WIS results with those of another clip setting (clip.json, as shown by the page's selector)."""
    if label == "0.5/99.5":
        return table
    C = json.loads(clip_file.read_text())["rows"]
    for r in table["rows"]:
        c = C[f"{r['name']}|{r['pi_clin']}|{r['pi_model'] or 'own'}"][label]
        r.update(ess_frac=c["ess_frac"], frac_at_lo=c["frac_at_lo"], frac_at_hi=c["frac_at_hi"],
                 values={**r["values"], **{k: c[k] for k in ("survival", "aux", "cd", "cd_total") if k in c}})
    return table


def main():
    global ESS_MIN, DEGENERATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--tab", default="grid_seed42")
    ap.add_argument("--cql", default="cql_seed42")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", default="0.5/99.5")
    ap.add_argument("--ess-min", type=float, default=ESS_MIN)
    ap.add_argument("--at-lo-max", type=float, default=DEGENERATE)
    a = ap.parse_args()
    ESS_MIN, DEGENERATE = a.ess_min, a.at_lo_max
    tab, out = ROOT / "runs" / a.tab, Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    table = at_clip(json.loads((tab / "table.json").read_text()), tab / "clip.json", a.clip)
    ours = lambda r: r["pi_model"] in (None, PI_MODEL)
    rows = {r["name"]: r for r in table["rows"] if r["pi_clin"] == CLIN and ours(r)}
    by_clin = {(r["name"], r["pi_clin"]): r for r in table["rows"] if ours(r)}
    result = lambda name, t=tab: json.loads((t / name / "result.json").read_text())
    clin = table["clinician"]
    numbers, sources = {}, {}

    def add(source, **kv):
        for k, v in kv.items():
            numbers[k], sources[k] = v, source

    agree_of = lambda name, t=tab: 100 * result(name, t)["agreement_with_clinicians"]
    T = f"runs/{a.tab}/table.json (clinician model {CLIN}, {PI_MODEL} over Q, clip {a.clip}, test half)"

    def policy_cells(label, name, r, res, indent=True, extra=True):
        v, bad = r["values"], not evaluable(r)
        agree = (f"{100 * res['agreement_with_clinicians']:.0f}" if "agreement_with_clinicians" in res
                 else f"{100 * res['test_accuracy']:.0f}" if "test_accuracy" in res else "--")
        cells = [("\\quad " if indent else "") + label + ("$^\\dagger$" if bad else ""), agree, f"{r['ess_frac']:.3f}",
                 f"{100 * r['frac_at_lo']:.0f}", f"{v['survival']['wis']:.1f}", interval(v["survival"])]
        if extra:
            cells += [interval(v["cd"], 0), interval(v["aux"]) if "aux" in v else "--"]
        return ("\\rowcolor{black!6} " if bad else "") + " & ".join(cells) + " \\\\"

    policy_row = lambda label, name, indent=True, extra=True: policy_cells(label, name, rows[name], result(name), indent, extra)
    selected = {m: next(n for n, r in rows.items() if n.startswith(f"s2_{m}_lam") and r.get("selected")) for m, _ in METHODS}
    lam_of = lambda name: name.split("lam")[1]

    # ---- main table, as in draft 1 (8 columns) and compact (6 columns, for the two-column layout)
    for fname, extra, ncol in (("main.tex", True, 8), ("main_compact.tex", False, 6)):
        dashes = " & ".join(["--"] * (2 if extra else 0))
        body = [f"Clinicians (observed) & -- & -- & -- & {clin['survival']:.1f} & --"
                + (f" & {clin['cd']:.0f} (return) & --" if extra else "") + " \\\\", "\\midrule",
                f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Stage-1 policy used directly (no Q-learning)}}}} \\\\",
                policy_row("AR policy, survivors", "s1_ar", extra=extra), policy_row("AR policy, all patients", "s1_ar_all", extra=extra),
                "\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Q-learning without a learned reward}}}} \\\\",
                policy_row("Terminal", "s2_ref_terminal", extra=extra), policy_row("CD", "s2_ref_cd", extra=extra),
                policy_row("CD + terminal", "s2_ref_cd_total", extra=extra)]
        for m, ml in METHODS:
            body += ["\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Q-learning with the {ml} auxiliary reward}}}} \\\\",
                     policy_row("Auxiliary", f"s2_{m}_aux", extra=extra),
                     policy_row(f"Auxiliary + $\\lambda\\,\\times$ terminal ($\\lambda={lam_of(selected[m])}$)", selected[m], extra=extra)]
            if extra or m == "ar":          # the compact table shows the fine-tuned arm for the AR reward only; the rest are in full.tex
                body.append(policy_row("Auxiliary, then terminal", f"s2_{m}_finetune", extra=extra))
        (out / fname).write_text("\n".join(body) + "\n")

    # ---- full table for the supplement: every stage-2 policy
    body = [policy_row("Terminal", "s2_ref_terminal", False), policy_row("CD", "s2_ref_cd", False),
            policy_row("CD + terminal", "s2_ref_cd_total", False)]
    for m, ml in METHODS:
        body += ["\\midrule", policy_row(f"{ml}: auxiliary", f"s2_{m}_aux", False)]
        body += [policy_row(f"{ml}: auxiliary + {l:g} $\\times$ terminal" + ("$^*$" if rows[f"s2_{m}_lam{l:g}"].get("selected") else ""),
                            f"s2_{m}_lam{l:g}", False) for l in LAMBDAS]
        body += [policy_row(f"{ml}: auxiliary, then terminal", f"s2_{m}_finetune", False)]
    (out / "full.tex").write_text("\n".join(body) + "\n")

    # ---- lambda sweep for the AR reward
    body, sweep = [], []
    for name, lam in [("s2_ar_aux", "0")] + [(f"s2_ar_lam{l:g}", f"{l:g}") for l in LAMBDAS]:
        r, res = rows[name], result(name)
        val = None if r["val_terminal"] is None else 100 * (1 + r["val_terminal"] / 20)
        s = r["values"]["survival"]
        body.append(" & ".join([lam + ("$^*$" if r.get("selected") else "") + ("" if evaluable(r) else "$^\\dagger$"),
                                f"{100 * res['agreement_with_clinicians']:.0f}", f"{r['ess_frac']:.3f}", f"{100 * r['frac_at_lo']:.0f}",
                                "--" if val is None else f"{val:.1f}", f"{s['wis']:.1f}", interval(s)]) + " \\\\")
        sweep.append({"lambda": float(lam), "agree": agree_of(name), "ess": r["ess_frac"], "at_lo": 100 * r["frac_at_lo"], "val_survival": val,
                      "test_survival": s["wis"], "diff": s["diff"], "ci": s["ci"], "selected": bool(r.get("selected")), "evaluable": evaluable(r)})
    (out / "lambda.tex").write_text("\n".join(body) + "\n")

    # ---- stage-1 table: the learned rewards on the training cohort
    from vaso import data
    tr, va, te = data.load(os.path.expanduser("~/Downloads/sample_data_oviss.csv"), os.path.expanduser("~/Downloads/oviss_sample_upmc.csv"))
    body = []
    for m, ml in METHODS:
        aux = np.load(tab / f"s1_{m}" / "aux_train.npy")[tr.mask]
        corr = np.corrcoef(aux, tr.rewards["cd"][tr.mask])[0, 1]
        res = result(f"s1_{m}")
        body.append(f"{ml} & {signed(aux.mean(), 3)} & {aux.std():.3f} & {signed(corr, 2)} & {res['epochs_run']} \\\\")
        add(f"runs/{a.tab}/s1_{m}/aux_train.npy over training steps",
            **{f"aux{m}mean": signed(aux.mean(), 3), f"aux{m}sd": f"{aux.std():.3f}", f"aux{m}corr": signed(corr, 2)})
        add(f"runs/{a.tab}/s1_{m}/result.json", **{f"epochs{m}": str(res["epochs_run"])})
    (out / "stage1.tex").write_text("\n".join(body) + "\n")

    # ---- numbers quoted in the text
    aux = np.load(tab / "s1_ar" / "aux_train.npy")
    prev = np.concatenate([np.zeros((len(tr), 1), int), tr.actions[:, :-1]], 1)
    later = tr.mask.copy(); later[:, 0] = False
    mu, sd = aux[tr.mask].mean(), aux[tr.mask].std()
    rep, chg = aux[later & (tr.actions == prev)].mean(), aux[later & (tr.actions != prev)].mean()
    ar, lam1 = result("s1_ar"), selected["ar"]
    q = lambda name, key: rows[name]["values"]["survival"][key]
    add("cohort files, aggregate counts (vaso/data.py)",
        ntrain=f"{len(tr):,}", ntrainsteps=f"{int(tr.mask.sum()):,}", ntrainsurv=f"{int((~tr.died).sum()):,}",
        trainmort=f"{100 * tr.died.mean():.1f}", nval=f"{len(va):,}", ntest=f"{len(te):,}",
        testsurv=f"{100 * (1 - te.died.mean()):.1f}", testmort=f"{100 * te.died.mean():.1f}",
        trainlen=f"{tr.mask.sum(1).mean():.1f}", testlen=f"{te.mask.sum(1).mean():.1f}",
        maxsteps=str(int(max(c.mask.sum(1).max() for c in (tr, va, te)))),
        trainrepeat=f"{100 * (prev == tr.actions)[later].mean():.0f}",
        trainvaso=f"{100 * (tr.actions[tr.mask] >= 5).mean():.0f}", testvaso=f"{100 * (te.actions[te.mask] >= 5).mean():.0f}")
    add(f"runs/{a.tab}/s1_ar/result.json",
        testrepeat=f"{100 * ar['repeat_last_accuracy']:.1f}", aracc=f"{100 * ar['test_accuracy']:.1f}",
        aracchange=f"{100 * ar['test_accuracy_change_steps']:.1f}", archangeshare=f"{100 * ar['change_step_share']:.1f}",
        arheldout=f"{ar['heldout_loss']:.3f}", arparams=f"{ar['parameters']:,}", artestlogp=signed(ar["test_mean_log_prob"], 2))
    add(f"runs/{a.tab}/{CLIN}/result.json", clintestlogp=signed(result(CLIN)["test_mean_log_prob"], 2))
    add(f"runs/{a.tab}/s1_ar/aux_train.npy with the logged actions (steps after the first)",
        auxrepeat=signed(rep, 2), auxchange=signed(chg, 2), auxrepeatstd=signed((rep - mu) / sd, 2), auxchangestd=signed((chg - mu) / sd, 2),
        auxoffset=signed(-mu / sd, 2), deathchanges=f"{20 * sd / (rep - chg):.1f}", deathchangesday=f"{20 * 0.95 ** 24 * sd / (rep - chg):.1f}")
    add(T, arsel=lam_of(lam1), arlamsurv=f"{q(lam1, 'wis'):.1f}", arlamdiff=interval(rows[lam1]["values"]["survival"]),
        arlamess=f"{rows[lam1]['ess_frac']:.2f}", arlamlo=f"{100 * rows[lam1]['frac_at_lo']:.0f}",
        arauxsurv=f"{q('s2_ar_aux', 'wis'):.1f}", arauxdiff=interval(rows["s2_ar_aux"]["values"]["survival"]),
        arauxess=f"{rows['s2_ar_aux']['ess_frac']:.2f}", arpoldiff=interval(rows["s1_ar"]["values"]["survival"]),
        arpoless=f"{rows['s1_ar']['ess_frac']:.2f}", arallpoldiff=interval(rows["s1_ar_all"]["values"]["survival"]),
        termlo=f"{100 * rows['s2_ref_terminal']['frac_at_lo']:.0f}", termess=f"{rows['s2_ref_terminal']['ess_frac']:.2f}",
        cdess=f"{rows['s2_ref_cd']['ess_frac']:.3f}", cdtotaless=f"{rows['s2_ref_cd_total']['ess_frac']:.3f}",
        cdcilo=signed(rows["s2_ref_cd"]["values"]["survival"]["ci"][0], 0), cdcihi=signed(rows["s2_ref_cd"]["values"]["survival"]["ci"][1], 0),
        reflomin=f"{100 * min(rows[n]['frac_at_lo'] for n in ('s2_ref_terminal', 's2_ref_cd', 's2_ref_cd_total')):.0f}",
        lamtwosurv=f"{q('s2_ar_lam2', 'wis'):.1f}", lamfourdiff=interval(rows["s2_ar_lam4"]["values"]["survival"]),
        lamfouress=f"{rows['s2_ar_lam4']['ess_frac']:.2f}", lamtwoess=f"{rows['s2_ar_lam2']['ess_frac']:.2f}",
        essmin=f"{ESS_MIN:g}", degenerate=f"{100 * DEGENERATE:.0f}")
    add(f"runs/{a.tab}/<run>/result.json, agreement_with_clinicians",
        arlamagree=f"{agree_of(lam1):.0f}", arauxagree=f"{agree_of('s2_ar_aux'):.0f}", termagree=f"{agree_of('s2_ref_terminal'):.0f}",
        cdagree=f"{agree_of('s2_ref_cd'):.0f}", cdtotalagree=f"{agree_of('s2_ref_cd_total'):.0f}", arftagree=f"{agree_of('s2_ar_finetune'):.0f}",
        arlamdepart=f"{100 - agree_of(lam1):.0f}", arauxdepart=f"{100 - agree_of('s2_ar_aux'):.0f}", lamfouragree=f"{agree_of('s2_ar_lam4'):.0f}",
        lamtwoagree=f"{agree_of('s2_ar_lam2'):.0f}")

    # stay-length figures from scripts/length_check.py (same clinician policy, same pi_model rule, clip 0.5/99.5)
    length = json.loads((tab / f"length_check_{CLIN}_{PI_MODEL}.json").read_text())
    strat = lambda key: (lambda e: f"{signed(e['stratified_diff'])} [{signed(e['stratified_ci'][0])}, {signed(e['stratified_ci'][1])}]")(length[key])
    lkey = lambda n: f"{n}|own" if n.startswith("s1_") else f"{n}|{PI_MODEL}"
    ok = [n for n, r in rows.items() if evaluable(r)]
    add(f"runs/{a.tab}/length_check_{CLIN}_{PI_MODEL}.json",
        stratlam=strat(lkey(lam1)), strataux=strat(lkey("s2_ar_aux")), stratpol=strat(lkey("s1_ar")),
        wlenlo=f"{min(length[lkey(n)]['weighted_mean_length'] for n in ok):.0f}",
        wlenhi=f"{max(length[lkey(n)]['weighted_mean_length'] for n in ok):.0f}",
        lamloshort=f"{100 * length[lkey(lam1)]['frac_at_lo_by_length'][0]:.0f}",
        lamlolong=f"{100 * length[lkey(lam1)]['frac_at_lo_by_length'][2]:.0f}")
    okq = [n for n in ok if n.startswith("s2_")]
    add(f"runs/{a.tab}/<run>/result.json, agreement_with_clinicians, over the evaluable stage-2 policies",
        evaldepartlo=f"{100 - max(agree_of(n) for n in okq):.0f}", evaldeparthi=f"{100 - min(agree_of(n) for n in okq):.0f}")
    add(T, nstagetwo=str(sum(n.startswith("s2_") for n in rows)))
    add(T, nevaluable=str(len(ok)), nevaluableq=str(len(okq)),
        evallolo=f"{100 * min(rows[n]['frac_at_lo'] for n in ok):.0f}", evallohi=f"{100 * max(rows[n]['frac_at_lo'] for n in ok):.0f}")
    others = [n for n in rows if n.startswith(("s2_maxent", "s2_gcl", "s2_iqlearn"))]
    agree = [agree_of(n) for n in others]
    add(T + "; agreement from result.json", otheragreelo=f"{min(agree):.0f}", otheragreehi=f"{max(agree):.0f}",
        otherlomin=f"{100 * min(rows[n]['frac_at_lo'] for n in others):.0f}", nother=str(len(others)),
        notherevaluable=str(sum(evaluable(rows[n]) for n in others)))

    # without clipping: ESS/N of every policy at the default setting
    clip = json.loads((tab / "clip.json").read_text())["rows"]
    unclipped = [clip[f"{n}|{CLIN}|{'own' if n.startswith('s1_') else PI_MODEL}"]["none"]["ess_frac"] for n in rows]
    add(f"runs/{a.tab}/clip.json, setting 'none'", unclipessmax=f"{max(unclipped):.3f}")

    # ---- sensitivity to the stand-in for the policy probabilities (same clinician model, same clip)
    alt = {pm: {r["name"]: r for r in table["rows"] if r["pi_clin"] == CLIN and r["pi_model"] == pm} for pm in ("eps", "surrogate")}
    s2 = [n for n in rows if n.startswith("s2_")]
    add(f"runs/{a.tab}/table.json, pi_model 'eps' (greedy with 1% uniform) and 'surrogate' (classifier fitted to greedy actions), clinician model {CLIN}",
        epslamdiff=interval(alt["eps"][lam1]["values"]["survival"]), epsauxess=f"{alt['eps']['s2_ar_aux']['ess_frac']:.2f}",
        surrlamess=f"{alt['surrogate'][lam1]['ess_frac']:.3f}", nsurrevaluable=str(sum(evaluable(alt["surrogate"][n]) for n in s2)),
        nepsevaluable=str(sum(evaluable(alt["eps"][n]) for n in s2)))
    chosen = {c: next(lam_of(r["name"]) for r in table["rows"] if r["pi_clin"] == c and r["pi_model"] == PI_MODEL
                      and r["name"].startswith("s2_ar_lam") and r.get("selected")) for c in sorted({r["pi_clin"] for r in table["rows"]})}
    valsurv = lambda n: 100 * (1 + rows[n]["val_terminal"] / 20)
    add(f"runs/{a.tab}/table.json, 'selected' flag of the AR lambda rows under each clinician model; val_terminal of lambda 1 and 2",
        nclinselfour=str(sum(v == "4" for v in chosen.values())), nclinselone=str(sum(v == "1" for v in chosen.values())),
        valmargin=f"{valsurv('s2_ar_lam1') - valsurv('s2_ar_lam2'):.1f}")

    # ---- sensitivity to the clinician model in the ratio
    body, sens = [], []
    for fam, fit in CLIN_MODELS:
        c = f"clin_{fam}_{fit}"
        lp = result(c)["test_mean_log_prob"]
        rl, rt = by_clin[(lam1, c)], by_clin[("s2_ref_terminal", c)]
        cell = lambda r: [interval(r["values"]["survival"]), f"{r['ess_frac']:.2f}", f"{100 * r['frac_at_lo']:.0f}", f"{100 * r['frac_at_hi']:.0f}"]
        label = {"transformer": "Transformer on history", "linear": "Linear on state", "dnn": "MLP on state"}[fam]
        body.append(" & ".join([label, {"val": "validation", "train": "training cohort", "both": "both"}[fit], signed(lp, 2)] + cell(rl) + cell(rt)) + " \\\\")
        sens.append({"family": fam, "fit": fit, "logp": lp, "lam1": rl["values"]["survival"], "lam1_ess": rl["ess_frac"], "lam1_lo": rl["frac_at_lo"],
                     "lam1_hi": rl["frac_at_hi"], "terminal": rt["values"]["survival"], "terminal_ess": rt["ess_frac"], "terminal_lo": rt["frac_at_lo"]})
    (out / "clin.tex").write_text("\n".join(body) + "\n")
    tf, st = [s for s in sens if s["family"] == "transformer"], [s for s in sens if s["family"] != "transformer"]
    rng = lambda xs, d=1: (signed(min(xs), d), signed(max(xs), d))
    add(f"runs/{a.tab}/table.json, rows for {lam1} and s2_ref_terminal under each clinician model ({PI_MODEL}, clip {a.clip}); "
        f"runs/{a.tab}/clin_*/result.json for log-likelihoods",
        clintranslo=rng([s["lam1"]["diff"] for s in tf])[0], clintranshi=rng([s["lam1"]["diff"] for s in tf])[1],
        clinstatelo=rng([s["lam1"]["diff"] for s in st])[0], clinstatehi=rng([s["lam1"]["diff"] for s in st])[1],
        clinstatehilo=f"{100 * min(s['lam1_hi'] for s in st):.0f}", clinstatehihi=f"{100 * max(s['lam1_hi'] for s in st):.0f}",
        termstatelo=rng([s["terminal"]["diff"] for s in st])[0], termstatehi=rng([s["terminal"]["diff"] for s in st])[1],
        termstateesslo=f"{min(s['terminal_ess'] for s in st):.2f}", termstateesshi=f"{max(s['terminal_ess'] for s in st):.2f}",
        clinstatelogplo=rng([s["logp"] for s in st], 2)[0], clinstatelogphi=rng([s["logp"] for s in st], 2)[1],
        nclinmodels=str(len(sens)))

    # ---- the conservative-penalty check: the same loss applied to the Q-function in stage 2
    cq = ROOT / "runs" / a.cql
    ctable = at_clip(json.loads((cq / "table.json").read_text()), cq / "clip.json", a.clip)
    crow = {r["name"]: r for r in ctable["rows"] if r["pi_clin"] == CLIN and r["pi_model"] == PI_MODEL}
    C = f"runs/{a.cql}/table.json (clinician model {CLIN}, {PI_MODEL} over Q, clip {a.clip}, test half)"
    cname = lambda base, al: base if al == 0 else f"{base}_cql{al:g}"
    families = [("s2_ref_terminal", "Terminal"), ("s2_ref_cd", "CD"), ("s2_ref_cd_total", "CD + terminal"), ("s2_ar_aux", "AR auxiliary"),
                ("s2_ar_lam1", "AR auxiliary + terminal"), ("s2_gcl_aux", "GCL auxiliary"), ("s2_iqlearn_aux", "IQ-Learn auxiliary")]
    # every stage-2 row of the main table, where the penalty tab holds it (runs/cql_main_seed42 holds all eleven)
    main_rows = [("s2_ref_terminal", "Terminal", None), ("s2_ref_cd", "CD", None), ("s2_ref_cd_total", "CD + terminal", None)]
    for m, ml in METHODS:
        main_rows += [(f"s2_{m}_aux", f"{ml} auxiliary", m), (selected[m], f"{ml} auxiliary + {lam_of(selected[m])} $\\times$ terminal", m)]
    main_rows = [x for x in main_rows if cname(x[0], 10) in crow]
    if len(main_rows) > len(families):
        families = [(b, l) for b, l, _ in main_rows]
    ccell = lambda r: ("\\cellcolor{black!6}" if not evaluable(r) else "") + f"{signed(r['values']['survival']['diff'])} ({r['ess_frac']:.2f})"
    full, compact, pen = [], [], []
    for base, label in families:
        cells = [ccell(crow[cname(base, al)]) for al in (0,) + ALPHAS]
        full.append(label + " & " + " & ".join(cells) + " \\\\")
        if base in ("s2_ref_terminal", "s2_ar_aux", "s2_ar_lam1"):
            compact.append(label + " & " + " & ".join(cells) + " \\\\")
        for al in (0,) + ALPHAS:
            r = crow[cname(base, al)]
            n = cname(base, al)
            ag = agree_of(n, cq) if (cq / n / "result.json").exists() else agree_of(n)
            pen.append({"reward": label, "alpha": al, "agree": ag, "ess": r["ess_frac"], "at_lo": 100 * r["frac_at_lo"],
                        "diff": r["values"]["survival"]["diff"], "ci": r["values"]["survival"]["ci"], "evaluable": evaluable(r),
                        "informative": r["ess_frac"] >= ESS_MIN and r["frac_at_lo"] < 0.99, "base": base})
    (out / "cql_full.tex").write_text("\n".join(full) + "\n")
    (out / "cql.tex").write_text("\n".join(compact) + "\n")
    # ---- main-text penalty table: each main-table reward with alpha chosen on validation (same rule as lambda)
    valsurv_c = lambda r: 100 * (1 + r["val_terminal"] / 20)
    body, chosen_alpha, picked, group = [], {}, [], "start"
    for base, label, m in main_rows:
        al = max(ALPHAS, key=lambda x: crow[cname(base, x)]["val_terminal"])
        r, n = crow[cname(base, al)], cname(base, al)
        flagged = [x for x in ALPHAS if crow[cname(base, x)].get("selected")]
        assert not flagged or flagged == [al], (base, al, flagged)          # the page marks the same alpha
        chosen_alpha[base], sv = al, r["values"]["survival"]
        if m != group and group != "start":
            body.append("\\midrule")
        group = m
        body.append(("\\rowcolor{black!6} " if not evaluable(r) else "") + " & ".join(
            [label + ("" if evaluable(r) else "$^\\dagger$"), f"{al:g}", f"{agree_of(n, cq):.0f}", f"{r['ess_frac']:.3f}", f"{100 * r['frac_at_lo']:.0f}",
             f"{sv['wis']:.1f}", interval(sv)]) + " \\\\")
        picked.append({"reward": label.replace("$\\times$", "x"), "base": base, "alpha": al, "agree": agree_of(n, cq), "ess": r["ess_frac"], "at_lo": 100 * r["frac_at_lo"],
                       "diff": sv["diff"], "ci": sv["ci"], "val_survival": valsurv_c(r), "evaluable": evaluable(r),
                       "no_penalty": {"agree": agree_of(base), "ess": rows[base]["ess_frac"], "at_lo": 100 * rows[base]["frac_at_lo"], "diff": rows[base]["values"]["survival"]["diff"]}})
    imit, imit_res = rows["s1_ar"], result("s1_ar")              # reference: the stage-1 policy used directly (imitation of survivors)
    body = ["Imitation (stage-1 policy) & -- & " + " & ".join(
        [f"{100 * imit_res['test_accuracy']:.0f}", f"{imit['ess_frac']:.3f}", f"{100 * imit['frac_at_lo']:.0f}",
         f"{imit['values']['survival']['wis']:.1f}", interval(imit["values"]["survival"])]) + " \\\\", "\\midrule"] + body
    (out / "penalty_main.tex").write_text("\n".join(body) + "\n")
    full = []
    for base, label in families:                 # every alpha, the chosen one starred
        cells = [ccell(crow[cname(base, al)]) + ("$^*$" if al and chosen_alpha.get(base) == al else "") for al in (0,) + ALPHAS]
        full.append(label + " & " + " & ".join(cells) + " \\\\")
    (out / "cql_full.tex").write_text("\n".join(full) + "\n")
    if picked:
        sig = [x for x in picked if x["ci"][0] > 0]
        base1 = [x["no_penalty"] for x in picked]
        add(C + "; alpha with the highest validation WIS estimate of survival (val_terminal, clip 0.5/99.5) among the penalised runs of each reward",
            npenrows=str(len(picked)), npeness=str(sum(x["ess"] >= ESS_MIN for x in picked)),
            penesslo=f"{min(x['ess'] for x in picked):.2f}", penesshi=f"{max(x['ess'] for x in picked):.2f}",
            penatlolo=f"{min(x['at_lo'] for x in picked):.0f}", penatlohi=f"{max(x['at_lo'] for x in picked):.0f}",
            pengainlo=signed(min(x["diff"] for x in picked)), pengainhi=signed(max(x["diff"] for x in picked)),
            npensig=str(len(sig)), alphagrid=", ".join(f"{x:g}" for x in ALPHAS))
        add(f"runs/{a.cql}/<run>/result.json, agreement_with_clinicians, for the chosen alpha of each reward",
            penagreelo=f"{min(x['agree'] for x in picked):.0f}", penagreehi=f"{max(x['agree'] for x in picked):.0f}")
        ok = [x for x in picked if x["ess"] >= ESS_MIN]
        by = {x["base"]: x for x in picked}
        gain = lambda b: interval({"diff": by[b]["diff"], "ci": by[b]["ci"]})
        with_term = [x for x in ok if x["base"] in ("s2_ref_terminal", "s2_ref_cd_total") or "_lam" in x["base"]]
        aux_only = [x for x in ok if x["base"].endswith("_aux")]
        add(C + "; rows of the main-text penalty table (tables/penalty_main.tex), alpha chosen on validation",
            penokesslo=f"{min(x['ess'] for x in ok):.2f}", penokesshi=f"{max(x['ess'] for x in ok):.2f}",
            penokatlolo=f"{min(x['at_lo'] for x in ok):.0f}", penokatlohi=f"{max(x['at_lo'] for x in ok):.0f}",
            pentermlo=signed(min(x["diff"] for x in with_term)), pentermhi=signed(max(x["diff"] for x in with_term)), npenterm=str(len(with_term)),
            penauxlo=signed(min(x["diff"] for x in aux_only)), penauxhi=signed(max(x["diff"] for x in aux_only)),
            pentermgain=gain("s2_ref_terminal"), pencdgain=gain("s2_ref_cd"), pencdtotalgain=gain("s2_ref_cd_total"),
            **{f"pen{m}lamgain": gain(selected[m]) for m, _ in METHODS if selected[m] in by},
            **{f"pen{m}lamalpha": f"{by[selected[m]]['alpha']:g}" for m, _ in METHODS if selected[m] in by},
            **{f"pen{m}lamess": f"{by[selected[m]]['ess']:.3f}" for m, _ in METHODS if selected[m] in by},
            penaralpha=f"{by['s2_ar_aux']['alpha']:g}")
        add(f"runs/{a.cql}/<run>/result.json, agreement_with_clinicians, rows of the penalty table with ESS/N at or above the threshold",
            penokagreelo=f"{min(x['agree'] for x in ok):.0f}", penokagreehi=f"{max(x['agree'] for x in ok):.0f}")
        bad = [x["no_penalty"] for x in picked if x["no_penalty"]["at_lo"] >= 99]
        add(T + "; agreement from result.json; main-table rewards with at least 99% of weights at the lower bound without the penalty",
            nopenbadagreelo=f"{min(x['agree'] for x in bad):.0f}", nopenbadagreehi=f"{max(x['agree'] for x in bad):.0f}")
        add(T + "; the same rewards without the penalty", nnopenatbound=str(sum(x["at_lo"] >= 99 for x in base1)),
            nopenagreelo=f"{min(x['agree'] for x in base1):.0f}", nopenagreehi=f"{max(x['agree'] for x in base1):.0f}")

    t1, t10, i1, a1 = crow["s2_ref_terminal_cql1"], crow["s2_ref_terminal_cql10"], crow["s2_iqlearn_aux_cql1"], crow["s2_ar_lam1_cql1"]
    add(C, cqltermdiff=interval(t1["values"]["survival"]), cqltermess=f"{t1['ess_frac']:.2f}", cqltermlo=f"{100 * t1['frac_at_lo']:.0f}",
        cqltermtendiff=interval(t10["values"]["survival"]), cqliqdiff=interval(i1["values"]["survival"]),
        cqlarlamdiff=interval(a1["values"]["survival"]), cqlarlamess=f"{a1['ess_frac']:.2f}")
    cok = [r for n, r in crow.items() if "_cql" in n and evaluable(r)]
    ten = [crow[cname(b, 10)] for b, _ in families]
    noterm = [crow[cname(b, al)] for b in ("s2_ar_aux", "s2_gcl_aux", "s2_iqlearn_aux", "s2_ref_cd") for al in ALPHAS]
    add(C, cqltenlo=signed(min(r["values"]["survival"]["diff"] for r in ten)), cqltenhi=signed(max(r["values"]["survival"]["diff"] for r in ten)),
        ncqltenevaluable=str(sum(evaluable(r) for r in ten)), ncqlevalpositive=str(sum(r["values"]["survival"]["diff"] > 0 for r in cok)),
        cqlnotermhi=signed(max(r["values"]["survival"]["diff"] for r in noterm if evaluable(r))))
    add(C, ncqlevaluable=str(len(cok)), cqlevallolo=f"{100 * min(r['frac_at_lo'] for r in cok):.0f}",
        cqlevallohi=f"{100 * max(r['frac_at_lo'] for r in cok):.0f}")
    add(f"runs/{a.cql}/s2_ref_terminal_cql1/result.json", cqltermagree=f"{agree_of('s2_ref_terminal_cql1', cq):.0f}")
    add(f"runs/{a.cql}/s2_ref_terminal_cql10/result.json", cqltermtenagree=f"{agree_of('s2_ref_terminal_cql10', cq):.0f}")

    # ---- stability of each reward across alpha, lambda and the clip setting (penalty section, second part).
    # informative = ESS/N at or above the threshold and fewer than 99% of trajectory weights at the lower clip bound
    # (when nearly every weight is at the bound, the estimate is the plain average of observed returns).
    informative = lambda r: r["ess_frac"] >= ESS_MIN and r["frac_at_lo"] < 0.99
    if picked:
        ar_bases, other = [b for b, _, m in main_rows if m == "ar"], [(b, l) for b, l, m in main_rows if m != "ar"]
        ar_all = [crow[cname(b, al)] for b in ar_bases for al in (0,) + ALPHAS]
        inf_alphas = {b: [al for al in (0,) + ALPHAS if informative(crow[cname(b, al)])] for b, _ in other}
        first = [v[0] for v in inf_alphas.values() if v]
        arlam = [crow[cname(selected["ar"], al)]["values"]["survival"]["diff"] for al in (0,) + ALPHAS]
        add(C + "; every alpha in {0} + the grid; informative = ESS/N >= threshold and < 99% of weights at the lower bound",
            narinfalpha=str(sum(informative(r) for r in ar_all)), narrowsalpha=str(len(ar_all)),
            aralphaesslo=f"{min(r['ess_frac'] for r in ar_all):.2f}", aralphaesshi=f"{max(r['ess_frac'] for r in ar_all):.2f}",
            aralphaatlohi=f"{100 * max(r['frac_at_lo'] for r in ar_all):.0f}",
            notherzeronotinf=str(sum(0 not in v for v in inf_alphas.values())), notherrewards=str(len(other)),
            firstinfalphalo=f"{min(first):g}", firstinfalphahi=f"{max(first):g}",
            nonlyalphaten=str(sum(v == [10] for v in inf_alphas.values())),
            arlamalphazero=signed(arlam[0]), arlamalphaten=signed(arlam[-1]),
            nnotinfalphaone=str(sum(1 not in v for v in inf_alphas.values())))
        term_bases = [b for b, _, _ in main_rows if b in ("s2_ref_terminal", "s2_ref_cd_total") or "_lam" in b]
        tt = [crow[cname(b, max(ALPHAS))]["values"]["survival"]["diff"] for b in term_bases]
        add(C + f"; the rewards that contain the terminal outcome, at alpha = {max(ALPHAS):g}",
            termtenlo=signed(min(tt)), termtenhi=signed(max(tt)), ntermrewards=str(len(term_bases)))
        print("  informative alphas per reward:", {l: inf_alphas[b] for b, l in other})
        add(T + "; lambda sweep of the AR reward (tables/lambda.tex)", nlameval=str(sum(x["evaluable"] for x in sweep)), nlam=str(len(sweep)),
            lamgainlo=signed(min(x["diff"] for x in sweep)), lamgainhi=signed(max(x["diff"] for x in sweep)),
            lamesslo=f"{min(x['ess'] for x in sweep):.2f}", lamesshi=f"{max(x['ess'] for x in sweep):.2f}")
        CLIPS = ["0.25/99.75", "0.5/99.5", "1/99", "2.5/97.5", "5/95", "10/90"]
        cc = json.loads((cq / "clip.json").read_text())["rows"]
        ess_at = lambda n: [cc[f"{n}|{CLIN}|{PI_MODEL}"][c]["ess_frac"] for c in CLIPS]
        ar0 = [e for b in ar_bases for e in ess_at(b)]
        ok_other = [x for x in picked if x["ess"] >= ESS_MIN and not x["base"].startswith("s2_ar")]
        unstable = [x for x in ok_other if min(ess_at(cname(x["base"], x["alpha"]))) < ESS_MIN]
        print("  penalised rows below the ESS threshold at some clip:", {x["reward"]: [f"{e:.3f}" for e in ess_at(cname(x["base"], x["alpha"]))] for x in unstable})
        add(f"runs/{a.cql}/clip.json; clip settings " + ", ".join(CLIPS),
            nclips=str(len(CLIPS)), clipfromlo=CLIPS[0].split("/")[0], clipfromhi=CLIPS[0].split("/")[1],
            cliptolo=CLIPS[-1].split("/")[0], cliptohi=CLIPS[-1].split("/")[1],
            arclipesslo=f"{int(min(ar0) * 100) / 100:.2f}", narclipok=str(sum(e >= ESS_MIN for e in ar0)), narclip=str(len(ar0)),
            nclipunstable=str(len(unstable)), nclipother=str(len(ok_other)))

        # the behaviour-cloning end of the path: agreement with clinicians at the largest alpha, every reward
        ag = {(b, al): agree_of(cname(b, al), cq) if al else agree_of(b) for b, _, _ in main_rows for al in (0,) + ALPHAS}
        top = max(ALPHAS)
        add(f"runs/{a.cql}/<run>/result.json, agreement_with_clinicians, every reward at alpha = {top:g}",
            agreetenlo=f"{min(ag[b, top] for b, _, _ in main_rows):.0f}", agreetenhi=f"{max(ag[b, top] for b, _, _ in main_rows):.0f}",
            arlamtenagree=f"{ag[selected['ar'], top]:.0f}")
        # the bar is imitation: the stage-1 policy used directly, under the same estimator
        isv = imit["values"]["survival"]
        noterm = [x for x in ok if x not in with_term]
        add(T + "; stage-1 AR policy (survivors) used directly", imitgain=signed(isv["diff"]), imitcihi=signed(isv["ci"][1]), imitcilo=signed(isv["ci"][0]))
        add(C + "; evaluable rows of the penalty table that contain the terminal reward: lower ends of the 95% intervals",
            pentermcilolo=signed(min(x["ci"][0] for x in with_term)), pentermcilohi=signed(max(x["ci"][0] for x in with_term)),
            npentermaboveimit=str(sum(x["ci"][0] > isv["ci"][1] for x in with_term)))
        add(C + "; evaluable rows of the penalty table without the terminal reward",
            pennotermlo=signed(min(x["diff"] for x in noterm)), pennotermhi=signed(max(x["diff"] for x in noterm)), npennoterm=str(len(noterm)),
            npennotermaboveimit=str(sum(x["ci"][0] > isv["ci"][1] for x in noterm)))
        # how the selection rule sees each candidate: validation ESS/N and share at the lower bound (clip 0.5/99.5)
        def val_diag(n):
            d = cq / n if (cq / n / "eval.json").exists() else tab / n
            e = json.loads((d / "eval.json").read_text())[f"val|{CLIN}|{PI_MODEL}"]
            return {"survival": 100 * (1 + e["terminal"]["wis"] / 20), "ess": e["diagnostics"]["ess_frac"], "at_lo": e["diagnostics"]["frac_at_lo"]}
        vd = {(b, al): val_diag(cname(b, al)) for b, _, _ in main_rows for al in (0,) + ALPHAS}
        usable = lambda b, al: vd[b, al]["ess"] >= ESS_MIN and vd[b, al]["at_lo"] < 0.99
        n_us = {b: sum(usable(b, al) for al in ALPHAS) for b, _, _ in main_rows}
        oth = [b for b, _ in other]
        sel_low = [b for b in oth if vd[b, chosen_alpha[b]]["ess"] < ESS_MIN]
        add(f"runs/{a.cql}/<run>/eval.json, validation half, clip 0.5/99.5; usable = ESS/N >= threshold and < 99% of weights at the lower bound",
            nvalusablemax=str(max(n_us[b] for b in oth)), nvalonlyten=str(sum(n_us[b] == 1 and usable(b, top) for b in oth)),
            narvalusable=str(sum(n_us[b] for b in ar_bases)), narval=str(len(ar_bases) * len(ALPHAS)), nselbelowess=str(len(sel_low)),
            selbelowesshi=f"{max(vd[b, chosen_alpha[b]]['ess'] for b in sel_low):.2f}")
        # the same rule restricted to usable candidates (a check, not the paper's rule)
        alt = {b: max((al for al in ALPHAS if usable(b, al)), key=lambda al: vd[b, al]["survival"]) for b, _, _ in main_rows}
        moved = [b for b, _, _ in main_rows if alt[b] != chosen_alpha[b]]
        alt_rows = [crow[cname(b, alt[b])] for b, _, _ in main_rows]
        print("  selection restricted to usable candidates moves:", {b: (chosen_alpha[b], alt[b], interval(crow[cname(b, alt[b])]["values"]["survival"])) for b in moved},
              "| selected with validation ESS/N below threshold:", {b: round(vd[b, chosen_alpha[b]]["ess"], 3) for b in sel_low})
        add(C + "; alpha chosen among candidates with a usable validation estimate only",
            naltmoved=str(len(moved)), naltevaluable=str(sum(evaluable(r) for r in alt_rows)),
            altiqauxgain=interval(crow[cname("s2_iqlearn_aux", alt["s2_iqlearn_aux"])]["values"]["survival"]),
            altgainlo=signed(min(crow[cname(b, alt[b])]["values"]["survival"]["diff"] for b in moved)),
            altgainhi=signed(max(crow[cname(b, alt[b])]["values"]["survival"]["diff"] for b in moved)))
        # appendix tables: agreement by alpha; validation estimate (ESS/N) by alpha
        lab = {b: l for b, l, _ in main_rows}
        (out / "cql_agree.tex").write_text("\n".join(
            lab[b] + " & " + " & ".join(f"{ag[b, al]:.0f}" for al in (0,) + ALPHAS) + " \\\\" for b, _, _ in main_rows) + "\n")
        ess2 = lambda x: f"{x:.2f}" if (float(f"{x:.2f}") >= ESS_MIN) == (x >= ESS_MIN) else f"{x:.3f}"
        vcell = lambda b, al: (("" if usable(b, al) else "\\cellcolor{black!6}") + f"{vd[b, al]['survival']:.1f} ({ess2(vd[b, al]['ess'])})"
                               + ("$^*$" if al and chosen_alpha[b] == al else ""))
        (out / "cql_val.tex").write_text("\n".join(
            lab[b] + " & " + " & ".join(vcell(b, al) for al in (0,) + ALPHAS) + " \\\\" for b, _, _ in main_rows) + "\n")

    add("command line of this script (--clip): percentiles at which hourly ratios and trajectory weights are clipped",
        cliplo=a.clip.split("/")[0], cliphi=a.clip.split("/")[1])
    add("clip setting of the validation estimates behind the 'selected' flag (scripts/run_grid.py, write_table)", selcliplo="0.5", selcliphi="99.5")
    add("lambda values tried in stage 2 (LAMBDAS in this script; runs s2_<method>_lam<value>)", lamgrid=", ".join(f"{l:g}" for l in LAMBDAS))
    for k, (v, src) in MANUAL.items():
        add("typed by hand; " + src, **{k: v})

    letters = lambda k: "".join(c for c in k if c.isalpha())
    macro = {k: "N" + letters(k) for k in numbers}
    assert len(set(macro.values())) == len(macro), "two keys give the same macro name"
    (out / "numbers.tex").write_text("".join(f"\\newcommand{{\\{macro[k]}}}{{{v}}}\n" for k, v in sorted(numbers.items())))

    # ---- evidence files
    plain = lambda v: v.replace("$", "")
    grounding = {f"number.{k}": {"macro": "\\" + macro[k], "value": plain(numbers[k]), "source": sources[k]} for k in sorted(numbers)}
    for fname, src in (("main_compact.tex", T), ("full.tex", T), ("lambda.tex", T), ("stage1.tex", f"runs/{a.tab}/s1_*/aux_train.npy, result.json"),
                       ("clin.tex", f"runs/{a.tab}/table.json, all clinician models"), ("cql.tex", C), ("cql_full.tex", C), ("penalty_main.tex", C),
                       ("cql_agree.tex", f"runs/{a.cql}/<run>/result.json, agreement_with_clinicians"),
                       ("cql_val.tex", f"runs/{a.cql}/<run>/eval.json, validation half, clip 0.5/99.5")):
        grounding[f"table.{fname[:-4]}"] = {"file": f"tables/{fname}", "source": src + "; agreement from each run's result.json"}
    (out / "paper_data.json").write_text(json.dumps({
        "generated_by": "scripts/make_tables.py", "tab": a.tab, "cql": a.cql, "seeds": 1,
        "evaluation": {"clinician_model": CLIN, "policy_probabilities": PI_MODEL, "clip": a.clip, "lambda_chosen_at_clip": "0.5/99.5",
                       "evaluable_rule": f"ESS/N >= {ESS_MIN} and share of weights at the lower bound < {DEGENERATE}"},
        "grounding_sources": grounding}, indent=1) + "\n")

    # ---- hourly importance ratios of the Table 1 policies and their estimates at every clip setting (scripts/ratio_dist.py)
    ratio_dist = None
    if (tab / "ratio_dist.json").exists() and a.clip == "2.5/97.5":
        ratio_dist = json.loads((tab / "ratio_dist.json").read_text())
        RP, clips_ = ratio_dist["policies"], [c for c in ratio_dist["clips"] if c != "none"]
        inf_ = lambda q, c: q["by_clip"][c]["ess"] >= ESS_MIN and q["by_clip"][c]["at_lo"] < 0.99
        n_inf = {q["name"]: sum(inf_(q, c) for c in clips_) for q in RP}
        near = [q for q in RP if n_inf[q["name"]] > 0]                       # policies with an informative estimate at some clip setting
        far = [q for q in RP if n_inf[q["name"]] == 0]
        wide = [c for c in clips_ if all(inf_(q, c) for q in near)]
        qv = lambda q, lev: 10 ** q["log10_quantiles"][ratio_dist["quantile_levels"].index(lev)]
        swing = [q["by_clip"][c]["diff"] for q in far for c in clips_]
        R_ = f"runs/{a.tab}/ratio_dist.json (scripts/ratio_dist.py; clinician model {CLIN}, test half)"
        add(R_ + "; informative = ESS/N >= threshold and < 99% of weights at the lower bound",
            nratiopolicies=str(len(RP)), nclipsettings=str(len(clips_)), nratioinf=str(len(near)), nrationever=str(len(far)),
            nclipallinf=str(len(wide)), clipallinflo=wide[0], clipallinfhi=wide[-1],
            farswinglo=signed(min(swing)), farswinghi=signed(max(swing)))
        add(R_ + "; hourly ratios pi_e / pi_b at the logged action, unclipped",
            ratiomednearlo=f"{min(qv(q, 50) for q in near):.2f}", ratiomednearhi=f"{max(qv(q, 50) for q in near):.2f}",
            ratiomedfarlo=f"{min(qv(q, 50) for q in far):.2f}", ratiomedfarhi=f"{max(qv(q, 50) for q in far):.2f}",
            ratiololo=f"{min(qv(q, 2.5) for q in RP):.3f}", ratiolohi=f"{max(qv(q, 2.5) for q in RP):.2f}",
            ratiohilo=f"{min(qv(q, 97.5) for q in RP):.1f}", ratiohihi=f"{max(qv(q, 97.5) for q in RP):.1f}",
            ratiobelowonefarlo=f"{100 * min(1 - q['share_above_1'] for q in far):.0f}", ratiobelowonefarhi=f"{100 * max(1 - q['share_above_1'] for q in far):.0f}")
        print("  informative at some clip:", [q["name"] for q in near], "| clip settings at which all of them are informative:", wide)
        # the clipping figure shows one policy per method: imitation, each learned reward and the CD reward plus terminal (lambda chosen on
        # validation), and the terminal reward alone
        shown = ["s1_ar"] + [selected[m] for m, _ in METHODS] + ["s2_ref_cd_total", "s2_ref_terminal"]
        ratio_dist["shown"] = shown
        SP_ = [q for q in RP if q["name"] in shown]
        ess_ok = [c for c in clips_ if all(q["by_clip"][c]["ess"] >= ESS_MIN for q in SP_)]
        first = ess_ok[0]
        assert ess_ok == clips_[clips_.index(first):], "ESS/N of the shown policies is not monotone in the clip setting"
        ratio_dist["ess_all_from"] = first
        low = [q["by_clip"][c]["diff"] for q in SP_ for c in clips_ if q["by_clip"][c]["ess"] < ESS_MIN]
        add(R_ + "; the policies shown in the clipping figure (one per method, lambda chosen on validation)",
            nclipshown=str(len(SP_)), clipessallfrom=first, nclipessall=str(len(ess_ok)),
            nshownflat=str(sum(q["by_clip"][first]["at_lo"] >= 0.99 for q in SP_)),
            shownlowesslo=signed(min(low)), shownlowesshi=signed(max(low)),
            nshownlowess=str(sum(any(q["by_clip"][c]["ess"] < ESS_MIN for c in clips_) for q in SP_)))

    fam_of = lambda n: ("none" if n.startswith("s2_ref") else next(ml for m, ml in METHODS if n.startswith(f"s2_{m}_")))
    arm_of = lambda n: ("reference" if n.startswith("s2_ref") else "auxiliary" if n.endswith("_aux") else "finetune" if n.endswith("_finetune") else "sum")
    policies = [{"name": n, "family": fam_of(n), "arm": arm_of(n), "agree": agree_of(n), "ess": r["ess_frac"], "at_lo": 100 * r["frac_at_lo"],
                 "diff": r["values"]["survival"]["diff"], "ci": r["values"]["survival"]["ci"], "evaluable": evaluable(r),
                 "informative": r["ess_frac"] >= ESS_MIN and r["frac_at_lo"] < 0.99, "selected": bool(r.get("selected")),
                 "lam": 0.0 if n.endswith("_aux") else float(n.split("lam")[1]) if "_lam" in n else None}
                for n, r in rows.items() if n.startswith("s2_")]
    # lambda sweep of the other learned rewards, without the conservative loss (Section 6.4, the lambda figure)
    lo_ = [x for x in policies if x["lam"] is not None and x["family"] != "AR"]
    add(T + "; MaxEnt, GCL and IQ-Learn rewards at lambda = 0 and the five values of the grid, no conservative loss",
        nlamother=str(len(lo_)), nlamotherinf=str(sum(x["informative"] for x in lo_)),
        lamotheragreelo=f"{min(x['agree'] for x in lo_):.0f}", lamotheragreehi=f"{max(x['agree'] for x in lo_):.0f}",
        lamotheratlolo=f"{int(min(x['at_lo'] for x in lo_))}",
        nlamotheress=str(sum(x["ess"] >= ESS_MIN for x in lo_)))
    (out / "figure_data.json").write_text(json.dumps({
        "observed_survival": clin["survival"], "policies": policies, "lambda_sweep": sweep, "penalty": pen, "clinician_models": sens, "penalty_main": picked, "ratio_dist": ratio_dist,
        "stage1": {n: {"ess": rows[n]["ess_frac"], "at_lo": 100 * rows[n]["frac_at_lo"], "diff": rows[n]["values"]["survival"]["diff"],
                       "ci": rows[n]["values"]["survival"]["ci"], "agree": 100 * result(n)["test_accuracy"]} for n in ("s1_ar", "s1_ar_all")}}, indent=1) + "\n")

    macro = {k: "N" + letters(k) for k in numbers}                    # again: numbers added after the first write (lambda sweep of the other rewards)
    assert len(set(macro.values())) == len(macro), "two keys give the same macro name"
    (out / "numbers.tex").write_text("".join(f"\\newcommand{{\\{macro[k]}}}{{{v}}}\n" for k, v in sorted(numbers.items())))
    pd_ = json.loads((out / "paper_data.json").read_text())
    pd_["grounding_sources"].update({f"number.{k}": {"macro": "\\" + macro[k], "value": plain(numbers[k]), "source": sources[k]} for k in numbers})
    (out / "paper_data.json").write_text(json.dumps(pd_, indent=1) + "\n")
    print(f"wrote {out}: table bodies, numbers.tex ({len(numbers)} numbers), paper_data.json, figure_data.json")
    for k, v in sorted(numbers.items()):
        print(f"  {k:18s} {v}")


if __name__ == "__main__":
    main()
