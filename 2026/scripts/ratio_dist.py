"""Distribution of the hourly importance ratios of every policy of the paper's Table 1, and their WIS estimates at every
clip setting (user, 2026-12-04: "how difficult it is to align the clipping standards across all the IRL and reward
learning methods").

    ../venv/bin/python scripts/ratio_dist.py            (from 2026/; CPU only, trains nothing)

Reads the saved arrays of runs/grid_seed42 (q_test.npy / logp_test.npy, the clinician model's p_test.npy) and the stored
clip analysis (clip.json, <run>/clip_eval.json). Writes runs/grid_seed42/ratio_dist.json: aggregates only (quantiles and a
histogram of log10 ratio per policy; clip bounds, estimate and diagnostics per clip setting). No patient-level value is
written or printed.

The saved arrays belong to the action labels in use before the bin-edge fix of 2026-12-04 (concerns.md 34), so the
actions are labelled here as they were then. The script checks itself: the 2.5th and 97.5th percentiles it computes must
equal the clip bounds stored when the policies were evaluated.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = sys.argv[:1]

from vaso import data  # noqa: E402


def labels_before_the_fix(vasopressin, norepinephrine):
    """vaso.data.discretise_actions as it was until 2026-12-04 (the 0.3 edge is 0.30000000000000004)."""
    edges = np.linspace(0, data.VP2_MAX, data.VP2_BINS + 1)
    vp2 = np.clip(np.digitize(np.clip(norepinephrine, 0, data.VP2_MAX), edges) - 1, 0, data.VP2_BINS - 1)
    return np.asarray(vasopressin).astype(int) * data.VP2_BINS + vp2


data.discretise_actions = labels_before_the_fix
import run_grid  # noqa: E402

TAB, CLIN = "grid_seed42", "clin_transformer_val"
POLICIES = [("s1_ar", "AR", "Imitation (AR policy, survivors)"), ("s1_ar_all", "AR", "AR policy, all patients"),
            ("s2_ar_aux", "AR", "AR auxiliary"), ("s2_ar_lam1", "AR", "AR auxiliary + terminal"), ("s2_ar_finetune", "AR", "AR auxiliary, then terminal"),
            ("s2_ref_terminal", "none", "Terminal"), ("s2_ref_cd", "CD", "CD"), ("s2_ref_cd_total", "CD", "CD + terminal"),
            ("s2_maxent_aux", "MaxEnt", "MaxEnt auxiliary"), ("s2_maxent_lam2", "MaxEnt", "MaxEnt auxiliary + terminal"),
            ("s2_gcl_aux", "GCL", "GCL auxiliary"), ("s2_gcl_lam2", "GCL", "GCL auxiliary + terminal"),
            ("s2_iqlearn_aux", "IQ-Learn", "IQ-Learn auxiliary"), ("s2_iqlearn_lam4", "IQ-Learn", "IQ-Learn auxiliary + terminal")]
QUANTILES = [0.1, 0.5, 1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 99.5, 99.9]
EDGES = np.round(np.arange(-14.0, 3.01, 0.1), 2)                # bins of log10 ratio; values outside are counted in the end bins


def main():
    tab = ROOT / "runs" / TAB
    ctx = run_grid.Ctx(tab)
    specs = {s["name"]: s for s in json.loads((tab / "tab.json").read_text())["experiments"]}
    clip = json.loads((tab / "clip.json").read_text())
    p_clin, mask = np.load(tab / CLIN / "p_test.npy"), ctx.test.mask
    out = {"clinician_model": CLIN, "split": "test", "quantile_levels": QUANTILES, "log10_edges": EDGES.tolist(), "clips": clip["clips"], "policies": []}
    for name, family, label in POLICIES:
        variant = "own" if specs[name]["kind"] == "ar" else "softmax"
        pm = run_grid.model_probs(ctx, specs[name], tab / name, "test", variant)
        r = (pm / p_clin)[mask]
        stored = json.loads((tab / name / "clip_eval.json").read_text())
        for pct in ((2.5, 97.5), (0.5, 99.5)):                  # self-check against the bounds stored at evaluation time
            lo, hi = np.percentile(r, pct)
            d = stored[f"{CLIN}|{variant}|{pct[0]:g}/{pct[1]:g}"]["diagnostics"]
            assert np.isclose(lo, d["clip_lo"], rtol=1e-6, atol=1e-300) and np.isclose(hi, d["clip_hi"], rtol=1e-6), (name, pct, lo, d["clip_lo"], hi, d["clip_hi"])
        lg = np.log10(np.maximum(r, 1e-300))
        per_clip = {}
        for c in clip["clips"]:
            row, d = clip["rows"][f"{name}|{CLIN}|{variant}"][c], stored[f"{CLIN}|{variant}|{c}"]["diagnostics"]
            per_clip[c] = {"clip_lo": d["clip_lo"], "clip_hi": d["clip_hi"] if np.isfinite(d["clip_hi"]) else None, "diff": row["survival"]["diff"], "ci": row["survival"]["ci"],
                           "ess": row["ess_frac"], "at_lo": row["frac_at_lo"], "at_hi": row["frac_at_hi"]}
        out["policies"].append({"name": name, "family": family, "label": label, "n_steps": int(r.size),
                                "log10_quantiles": [float(x) for x in np.percentile(lg, QUANTILES)],
                                "share_above_1": float((r > 1).mean()), "log10_hist": np.histogram(np.clip(lg, EDGES[0], EDGES[-1] - 1e-9), EDGES)[0].tolist(),
                                "by_clip": per_clip})
        q = dict(zip(QUANTILES, out["policies"][-1]["log10_quantiles"]))
        print(f"  {name:18s} steps {r.size:6d}   log10 ratio: p2.5 {q[2.5]:7.2f}  median {q[50]:6.2f}  p97.5 {q[97.5]:5.2f}   bounds check passed")
    (tab / "ratio_dist.json").write_text(json.dumps(out) + "\n")
    print(f"wrote {tab / 'ratio_dist.json'}")


if __name__ == "__main__":
    main()
