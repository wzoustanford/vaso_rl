"""MaxEnt IRL as in the legacy maxent_irl_full_recovery.py, with the transformer as the reward model.

The model output is the step reward r(h_t, .). Rewards of the clinician's actions are summed over windows of 6
consecutive hours, R_w = sum_{t in w} r(h_t, a_t). Windows are put in random groups of 64, and within a group

    loss = - sum_w log( exp(R_w) / sum_{w'} exp(R_w') )

Only demonstration windows enter the loss; the normaliser is taken over the other windows of the group. This is
the legacy objective unchanged (see concerns.md 14).
"""
import torch
import torch.nn.functional as F

from ..model import CausalTransformer
from . import common

WINDOW, GROUP, LR = 6, 64, 1e-3


class RewardModel(CausalTransformer):
    def reward(self, states, actions, mask):
        return self(states, actions)


def loss(model, batch):
    r = model(batch["states"], batch["actions"]).gather(-1, batch["actions"][..., None]).squeeze(-1) * batch["mask"]
    c = F.pad(r.cumsum(1), (1, 0))
    R = (c[:, WINDOW:] - c[:, :-WINDOW])[batch["mask"][:, WINDOW - 1:]]       # every window of 6 real steps
    g = None if model.training else torch.Generator().manual_seed(0)           # fixed grouping when evaluating
    R = R[torch.randperm(len(R), generator=g).to(R.device)]
    groups = R[:len(R) // GROUP * GROUP].view(-1, GROUP)
    return -F.log_softmax(groups, dim=1).sum(1).mean()


def run(ctx, spec, run, seed):
    torch.manual_seed(seed)
    return common.fit_and_save(ctx, spec, run, seed, RewardModel(**spec.get("model_args", {})), loss, LR)
