import json, sys, os
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_grid as G
from vaso import track
ctx = G.Ctx(track.ROOT / "runs" / "grid_seed42"); R = track.ROOT / "runs"
g = 0.95
def rtg(r, m):                       # discounted return-to-go of the logged trajectory
    out = np.zeros(r.shape, np.float64)
    for t in range(r.shape[1] - 1, -1, -1):
        out[:, t] = np.where(m[:, t], r[:, t], 0) + g * (out[:, t + 1] if t + 1 < r.shape[1] else 0)
    return out
sp = ctx.splits
print("per-step reward: " + "; ".join(f"{k}: mean {sp['train'].rewards[k][sp['train'].mask].mean():.2f}, max {sp['train'].rewards[k][sp['train'].mask].max():.0f}, min {sp['train'].rewards[k][sp['train'].mask].min():.0f}" for k in ("cd","cd_total","terminal")))
for k in ("cd_total","terminal"):
    G_ = rtg(sp["train"].rewards[k], sp["train"].mask)[sp["train"].mask]
    print(f"logged discounted return-to-go, {k}, train: mean {G_.mean():.1f}, 1st pct {np.percentile(G_,1):.1f}, 99th pct {np.percentile(G_,99):.1f}, max {G_.max():.1f}")
runs = [("grid_seed42","s2_ref_cd_total","cd_total"),("grid_seed42","s2_ref_cd","cd"),("grid_seed42","s2_ref_terminal","terminal"),
        ("cql_seed42","s2_ref_cd_total_cql1","cd_total"),("cql_seed42","s2_ref_cd_total_cql10","cd_total"),("cql_seed42","s2_ref_terminal_cql1","terminal")]
for tab, name, rk in runs:
    print(f"\n== {name} (reward {rk})")
    for split in ("train","val","test"):
        s = sp[split]; m = s.mask; q = np.load(R/tab/name/f"q_{split}.npy").astype(np.float64)
        a = s.actions; qa = np.take_along_axis(q, a[..., None], -1)[..., 0]; v = q.max(-1); gr = q.argmax(-1)
        nxt = np.concatenate([v[:, 1:], np.zeros_like(v[:, :1])], 1); has = np.concatenate([m[:, 1:], np.zeros_like(m[:, :1])], 1)
        r = s.rewards[rk]; y = r + g * nxt * has; td = ((qa - y) ** 2)[m].mean()
        Gt = rtg(r, m)
        prev = np.concatenate([np.full((len(a),1),-1), a[:, :-1]], 1); later = m.copy(); later[:,0]=False
        print(f"  {split:5s} agree {100*(gr==a)[m].mean():5.1f}% | greedy = previous logged action {100*(gr==prev)[later].mean():5.1f}% (clinicians {100*(a==prev)[later].mean():.0f}%) | TD error {td:6.2f} | "
              f"Q(logged action) {qa[m].mean():7.1f} vs logged return-to-go {Gt[m].mean():6.1f} (corr {np.corrcoef(qa[m],Gt[m])[0,1]:.2f}) | max_a Q {v[m].mean():7.1f}, 99th pct {np.percentile(v[m],99):7.1f} | gap max-logged {(v-qa)[m].mean():5.1f}")
    s = sp["test"]; q = np.load(R/tab/name/"q_test.npy"); gr = q.argmax(-1)[s.mask]
    print("  test action shares %: clinicians", np.round(100*np.bincount(s.actions[s.mask],minlength=10)/s.mask.sum()).astype(int).tolist(), "| greedy", np.round(100*np.bincount(gr,minlength=10)/len(gr)).astype(int).tolist())
