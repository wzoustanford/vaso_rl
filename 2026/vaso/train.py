"""One training loop for every objective: Adam, early stopping on a held-out set of patients.

`loss_fn(model, batch)` defines the objective; `batch` holds tensors "states", "actions", "mask" and every reward
column of the split. With a held-out set, the best held-out weights are restored at the end. With `heldout=None`
(Q-learning) training runs for a fixed number of epochs and the final weights are kept.

A model may define `param_groups(lr)` (its own learning rates) and `after_step()` (e.g. target-network update).
"""
import copy
import time

import numpy as np
import torch


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def batches(split, batch_size, device, rng=None):
    order = np.arange(len(split)) if rng is None else rng.permutation(len(split))
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        L = int(split.mask[idx].sum(1).max())                       # trim the padding this batch does not need
        batch = {"states": split.states[idx, :L], "actions": split.actions[idx, :L], "mask": split.mask[idx, :L]}
        batch.update({k: v[idx, :L] for k, v in split.rewards.items()})
        yield {k: torch.as_tensor(v, device=device) for k, v in batch.items()}


@torch.no_grad()
def mean_loss(model, loss_fn, split, device, batch_size=256) -> float:
    """Loss per step over a whole split (each batch weighted by its number of real steps)."""
    model.eval()
    total = steps = 0
    for b in batches(split, batch_size, device):
        n = int(b["mask"].sum())
        total, steps = total + float(loss_fn(model, b)) * n, steps + n
    return total / steps


def fit(model, loss_fn, train, heldout, *, device, epochs=300, patience=20, lr=1e-3, batch_size=64, seed=42,
        run=None) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(model.param_groups(lr) if hasattr(model, "param_groups") else params, lr=lr)
    best, best_state, best_epoch, t0 = float("inf"), None, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = steps = 0
        for b in batches(train, batch_size, device, rng):
            opt.zero_grad()
            loss = loss_fn(model, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if hasattr(model, "after_step"):
                model.after_step()
            n = int(b["mask"].sum())
            total, steps = total + float(loss.detach()) * n, steps + n
        if heldout is None:
            if run is not None:
                run.log(epoch=epoch, loss=total / steps, seconds=time.time() - t0)
            continue
        held = mean_loss(model, loss_fn, heldout, device)
        if run is not None:
            run.log(epoch=epoch, heldout_loss=held, seconds=time.time() - t0)
        if held < best:
            best, best_state, best_epoch = held, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    if heldout is None:
        return {"epochs_run": epoch, "final_loss": total / steps, "seconds": time.time() - t0}
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "epochs_run": epoch, "heldout_loss": best, "seconds": time.time() - t0}
