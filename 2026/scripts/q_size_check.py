"""Is the stage-2 Q-network too large for the data, and does it overfit? A new tab, runs/q_size_seed42.

    ../venv/bin/python scripts/q_size_check.py --size small        (one of: small, default, large)

Q-learning on the clinician-designed + terminal reward, no penalty, 100 epochs, settings of vaso/qlearn.py, at three
network sizes. 10% of the training patients are held out (same hospitals, never trained on). Every 5 epochs the
Q-learning loss is measured without dropout on the training part, the held-out part and the UPMC test half, with the
share of steps on which the greedy action equals the clinician's. Overfitting would show as a held-out loss that
rises while the training loss falls, more so for the larger network.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid as G
from vaso import data, qlearn, track, train
from vaso.data import Split
from vaso.model import CausalTransformer

SIZES = {"small": {"width": 32, "layers": 1, "ff": 64}, "default": {}, "large": {"width": 128, "layers": 4, "ff": 256}}
REWARD, EPOCHS, EVERY = "cd_total", 100, 5
ap = argparse.ArgumentParser()
ap.add_argument("--size", required=True, choices=list(SIZES))
ap.add_argument("--plan-only", action="store_true")
a = ap.parse_args()
tab = track.ROOT / "runs" / "q_size_seed42"
tab.mkdir(parents=True, exist_ok=True)
specs = [{"name": f"q_{k}", "label": f"{k}: " + (", ".join(f"{x} {y}" for x, y in v.items()) or "width 64, layers 2, ff 128"), "group": "Q-learning on CD + terminal, no penalty, 10% of training patients held out",
          "kind": "q", "reward": REWARD, "max_epochs": EPOCHS, "model_args": v} for k, v in SIZES.items()]
if not (tab / "tab.json").exists():
    (tab / "tab.json").write_text(json.dumps({"title": "Q-network size check", "created": time.time(), "experiments": specs,
        "description": "Does the stage-2 Q-network overfit? Q-learning on the clinician-designed + terminal reward at three network sizes, with 10% of training patients held out. "
                       "Loss on the training part, the held-out part and the UPMC test half every 5 epochs (scripts/q_size_check.py)."}, indent=1))
if a.plan_only:
    sys.exit()
spec = next(s for s in specs if s["name"] == f"q_{a.size}")
pid_file = tab / f"runner.{os.getpid()}.pid"
pid_file.write_text(str(os.getpid()))
ctx = G.Ctx(tab)
as_q = lambda s: Split(s.patient_ids, s.states, s.actions, s.mask, s.died, {"reward": s.rewards[REWARD]})
inner, held = (as_q(s) for s in data.split_off(ctx.train, 0.1, G.SEED))
test = as_q(ctx.test)
torch.manual_seed(G.SEED)
model = qlearn.DoubleQ(alpha=0.0)
model.q1, model.q2 = CausalTransformer(**spec["model_args"]), CausalTransformer(**spec["model_args"])
model.t1, model.t2 = (copy.deepcopy(q).requires_grad_(False) for q in (model.q1, model.q2))


def agreement(split):
    q = qlearn.q_values(model, split, ctx.device)
    qa = np.take_along_axis(q, split.actions[..., None], -1)[..., 0]
    return float((q.argmax(-1) == split.actions)[split.mask].mean()), float((q.max(-1) - qa)[split.mask].mean())


class Run(G.Run):
    def log(self, **row):
        if row["epoch"] % EVERY == 0 or row["epoch"] == 1:
            for name, split in (("train", inner), ("heldout", held), ("test", test)):
                row[f"{name}_eval_loss"] = train.mean_loss(model, qlearn.loss, split, ctx.device)
            row["heldout_loss"] = row["heldout_eval_loss"]                     # shown by the page
            row["heldout_agree"], row["heldout_gap"] = agreement(held)
        super().log(**row)


run = Run(tab, spec["name"], spec)
info = train.fit(model, qlearn.loss, inner, None, device=ctx.device, seed=G.SEED, epochs=EPOCHS, lr=qlearn.LR, batch_size=qlearn.BATCH, run=run)
info["parameters"] = sum(p.numel() for p in model.q1.parameters())
for name, split in (("train", inner), ("heldout", held), ("test", test)):
    info[f"{name}_eval_loss"] = train.mean_loss(model, qlearn.loss, split, ctx.device)
    info[f"{name}_agree"], info[f"{name}_gap"] = agreement(split)
info["summary"] = (f"{info['parameters']:,} parameters per network; loss train {info['train_eval_loss']:.1f}, held out {info['heldout_eval_loss']:.1f}, UPMC test {info['test_eval_loss']:.1f}; "
                   f"agreement with clinicians train {info['train_agree']:.1%}, held out {info['heldout_agree']:.1%}, test {info['test_agree']:.1%}")
(run.dir / "result.json").write_text(json.dumps(info, indent=1))
pid_file.unlink(missing_ok=True)
print(time.strftime("%H:%M:%S"), spec["name"], info["summary"])
