"""IQ-Learn as in the legacy run_iq_learn_block_discrete.py (chi-squared divergence, "value_expert" loss), with
the transformer as the Q-function.

    V(h)  = temp * logsumexp(Q(h, .) / temp)
    y_t   = gamma * V_target(h_{t+1})                     (0 at the last step)
    r_t   = Q(h_t, a_t) - y_t                             the recovered reward
    loss  = - mean r_t + mean (V(h_t) - y_t) + mean r_t^2 / (4 alpha)

All means are over demonstration steps. Legacy settings kept: gamma 0.99, temp 0.001, alpha 0.5, target update
0.005, learning rate 1e-4. Change from the legacy code: one Q network instead of two.
"""
import copy

import torch
import torch.nn as nn

from ..model import CausalTransformer
from . import common

GAMMA, TEMP, ALPHA, TAU, LR = 0.99, 0.001, 0.5, 0.005, 1e-4


def soft_value(q):
    return TEMP * torch.logsumexp(q / TEMP, dim=-1)


def next_value(v, mask):
    """V(h_{t+1}) aligned to step t; 0 at the last real step and at padding."""
    nxt = torch.cat([v[:, 1:], torch.zeros_like(v[:, :1])], dim=1)
    has_next = torch.cat([mask[:, 1:], torch.zeros_like(mask[:, :1])], dim=1)
    return nxt * has_next


class IQ(nn.Module):
    def __init__(self, **model_args):
        super().__init__()
        self.q = CausalTransformer(**model_args)
        self.target = copy.deepcopy(self.q).requires_grad_(False)

    def after_step(self):
        with torch.no_grad():
            for p, t in zip(self.q.parameters(), self.target.parameters()):
                t.mul_(1 - TAU).add_(TAU * p)

    def reward(self, states, actions, mask):
        """Q(h_t, .) - gamma V_target(h_{t+1}), for the next history actually observed."""
        y = GAMMA * next_value(soft_value(self.target(states, actions)), mask)
        return self.q(states, actions) - y[..., None]


def loss(model, batch):
    s, a, m = batch["states"], batch["actions"], batch["mask"]
    q = model.q(s, a)
    with torch.no_grad():
        y = GAMMA * next_value(soft_value(model.target(s, a)), m)
    r = (q.gather(-1, a[..., None]).squeeze(-1) - y)[m]
    return -r.mean() + (soft_value(q) - y)[m].mean() + (r ** 2).mean() / (4 * ALPHA)


def run(ctx, spec, run, seed):
    torch.manual_seed(seed)
    return common.fit_and_save(ctx, spec, run, seed, IQ(**spec.get("model_args", {})), loss, LR)
