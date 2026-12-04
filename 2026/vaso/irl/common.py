"""Shared by the reward-learning objectives: train on the demonstrations, then save the learned reward."""
import numpy as np
import torch

from .. import data, train
from . import ar


@torch.no_grad()
def reward_table(reward_fn, split, device, batch_size=256) -> np.ndarray:
    """reward_fn(states, actions, mask) -> (N, L, n_actions); returns the reward of the action taken, (N, L)."""
    out = []
    for i in range(0, len(split), batch_size):
        s = torch.as_tensor(split.states[i:i + batch_size], device=device)
        a = torch.as_tensor(split.actions[i:i + batch_size], device=device)
        m = torch.as_tensor(split.mask[i:i + batch_size], device=device)
        out.append(reward_fn(s, a, m).cpu().numpy())
    return ar.taken(np.concatenate(out), split).astype(np.float32)


def fit_and_save(ctx, spec, run, seed, model, loss_fn, lr) -> dict:
    """Early stopping on ctx.fit_and_stop(spec): UPMC validation for the revamped grid, 10% of the demonstrations held
    out for the earlier tabs. The auxiliary reward r(h_t, a_t) is saved for every split as aux_<split>.npy."""
    inner, held = ctx.fit_and_stop(spec)
    info = train.fit(model, loss_fn, inner, held, device=ctx.device, seed=seed, epochs=spec["max_epochs"], lr=lr, run=run)
    torch.save(model.state_dict(), run.dir / "model.pt")
    model.eval()
    for name, split in ctx.splits.items():
        np.save(run.dir / f"aux_{name}.npy", reward_table(model.reward, split, ctx.device))
    aux, tr = np.load(run.dir / "aux_train.npy"), ctx.train
    r = aux[tr.mask]
    info.update(aux_mean=float(r.mean()), aux_std=float(r.std()),
                corr_with_cd=float(np.corrcoef(r, tr.rewards["cd"][tr.mask])[0, 1]) if r.std() > 0 else 0.0)
    info["summary"] = f"reward mean {info['aux_mean']:.3f}, sd {info['aux_std']:.3f}, correlation with CD reward {info['corr_with_cd']:.2f}"
    return info
