"""Guided cost learning as in the legacy run_gcl_learn_block_discrete.py, with transformers.

Two transformers: a cost c(h_t, .) and a sampler Q(h_t, .) with q(a | h_t) = softmax(Q). Per step, with the
clinician's action a_t and the sampler's most likely action a'_t:

    loss = mean_t c(h_t, a_t) + log mean over {(a_t, 1), (a'_t, q(a'_t | h_t))} of exp(-c(h_t, a)) / q

The reward is r = -c. Changes from the legacy code: one sampler network instead of two; learning rates 1e-3
(cost) and 1e-4 (sampler) instead of 1e-2 and 1e-4.
"""
import math

import torch
import torch.nn as nn

from ..model import CausalTransformer
from . import common

LR = 1e-3


class GCL(nn.Module):
    def __init__(self, **model_args):
        super().__init__()
        self.cost, self.sampler = CausalTransformer(**model_args), CausalTransformer(**model_args)

    def reward(self, states, actions, mask):
        return -self.cost(states, actions)

    def param_groups(self, lr):
        return [{"params": self.cost.parameters(), "lr": lr, "weight_decay": 1e-4},
                {"params": self.sampler.parameters(), "lr": lr / 10}]


def loss(model, batch):
    s, a, m = batch["states"], batch["actions"], batch["mask"]
    cost, q = model.cost(s, a)[m], torch.softmax(model.sampler(s, a)[m], dim=-1)          # (steps, n_actions)
    q_sample, a_sample = q.max(dim=-1)
    c_demo = cost.gather(1, a[m][:, None]).squeeze(1)
    c_all = torch.cat([c_demo, cost.gather(1, a_sample[:, None]).squeeze(1)])
    q_all = torch.cat([torch.ones_like(q_sample), q_sample])
    log_z = torch.logsumexp(-c_all - torch.log(q_all + 1e-7), dim=0) - math.log(len(c_all))
    return c_demo.mean() + log_z


def run(ctx, spec, run, seed):
    torch.manual_seed(seed)
    return common.fit_and_save(ctx, spec, run, seed, GCL(**spec.get("model_args", {})), loss, LR)
