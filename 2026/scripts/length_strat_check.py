import json, sys, os
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_grid as G
from vaso import track, wis
ctx = G.Ctx(track.ROOT / "runs" / "grid_seed42"); te = ctx.test; m = te.mask; cq = track.ROOT / "runs" / "cql_seed42"
specs = {e["name"]: e for e in json.loads((ctx.dir / "tab.json").read_text())["experiments"]}
cspecs = {e["name"]: e for e in json.loads((cq / "tab.json").read_text())["experiments"]}
pc = np.load(ctx.dir / "clin_transformer_val" / "p_test.npy")
T = m.sum(1); surv = (~te.died).astype(float)
cd = np.where(m, te.rewards["cd"], 0).sum(1).astype(float); cdt = np.where(m, te.rewards["cd_total"], 0).sum(1).astype(float)
edges = [0, 12, 24, 36, 48, 72, 200]                                   # six strata of stay length (hours)
strata = np.digitize(T, edges[1:-1], right=True)
draws = np.random.RandomState(42).randint(0, len(T), size=(1000, len(T)))
def strat(w, y, idx):
    out = 0.0
    for k in range(6):
        sel = strata[idx] == k
        if sel.any() and w[idx][sel].sum() > 0:
            out += sel.mean() * ((w[idx][sel] * y[idx][sel]).sum() / w[idx][sel].sum() - y[idx][sel].mean())
    return out
def both(w, y, scale=1.0):
    plain = scale * (wis.wis(w, y) - y.mean()); s = scale * strat(w, y, np.arange(len(T)))
    b = scale * np.array([strat(w, y, i) for i in draws]); return f"{plain:+6.1f} -> {s:+5.1f} [{np.percentile(b,2.5):+5.1f},{np.percentile(b,97.5):+5.1f}]"
print("observed: survival %.1f%%, CD return %.1f, CD+terminal return %.1f, CD per hour %.2f; strata shares" % (100*surv.mean(), cd.mean(), cdt.mean(), (cd/T).mean()), np.round(np.bincount(strata)/len(T),2))
print("each cell: plain WIS difference -> length-stratified difference [95% CI]   (clip 2.5/97.5, transformer clinician model, softmax)")
print(f"{'policy':24s} {'survival (points)':>30s} {'CD return':>30s} {'CD + terminal return':>30s} {'CD per hour (plain)':>20s}")
for name in ["s2_ref_cd_total","s2_ref_cd_total_cql1","s2_ref_cd_total_cql10","s2_ref_cd_cql10","s2_ref_terminal_cql1","s2_ar_aux","s2_ar_lam1","s2_iqlearn_aux_cql1","s2_gcl_aux_cql10","s1_ar"]:
    sp, d = (specs[name], ctx.dir/name) if name in specs else (cspecs[name], cq/name)
    pm = G.model_probs(ctx, sp, d, "test", "own" if sp["kind"]=="ar" else "softmax")
    w,_,(lo,hi) = wis.trajectory_weights(pm, pc, m, (2.5, 97.5))
    rate = cd / T
    print(f"{name:24s} {both(w,surv,100):>30s} {both(w,cd):>30s} {both(w,cdt):>30s} {wis.wis(w,rate)-rate.mean():+20.2f}")
