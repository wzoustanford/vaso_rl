"""Autoregressive objective: predict the clinician's action at each hour from the history.

One softmax over the model output z(h_t, .). The model is the policy, pi(a | h_t) = softmax(z(h_t, .)), and z is
the soft Q-value up to a per-history constant that the loss leaves free (plan.md 2.3). The auxiliary reward is
the part the data determine:  r_t = log pi(a_t | h_t).
"""
import numpy as np
import torch
import torch.nn.functional as F


def loss(model, batch: dict) -> torch.Tensor:
    z = model(batch["states"], batch["actions"])
    return F.cross_entropy(z[batch["mask"]], batch["actions"][batch["mask"]])


@torch.no_grad()
def log_policy(model, split, device, batch_size=256) -> np.ndarray:
    """log pi(a | h_t) for every patient, step and action: (N, L, n_actions)."""
    model.eval()
    out = []
    for i in range(0, len(split), batch_size):
        s = torch.as_tensor(split.states[i:i + batch_size], device=device)
        a = torch.as_tensor(split.actions[i:i + batch_size], device=device)
        out.append(F.log_softmax(model(s, a), dim=-1).cpu().numpy())
    return np.concatenate(out)


def taken(values: np.ndarray, split) -> np.ndarray:
    """Pick the value at the clinician's action: (N, L, n_actions) -> (N, L), zero at padding."""
    v = np.take_along_axis(values, split.actions[..., None], axis=2)[..., 0]
    return np.where(split.mask, v, 0.0)


def auxiliary_reward(log_pi: np.ndarray, split) -> np.ndarray:
    """r_t = log pi(a_t | h_t), (N, L)."""
    return taken(log_pi, split).astype(np.float32)
