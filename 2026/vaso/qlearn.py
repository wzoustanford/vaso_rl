"""Stage 2: offline Q-learning on a chosen reward, with the transformer as the Q-function.

As in the legacy run_block_discrete_cql_allalphas.py with alpha = 0 (no conservative loss): two Q networks and
their targets,

    y_t  = r_t + gamma * max_a min(Q1', Q2')(h_{t+1}, a)       (no bootstrap at the last step)
    loss = mean (Q1(h_t, a_t) - y_t)^2 + mean (Q2(h_t, a_t) - y_t)^2

gamma 0.95, learning rate 1e-3, target update 0.8 after every step, 100 epochs, final weights kept.
h_{t+1} contains the clinician's action a_t, so one pass over a trajectory gives every target.
The policy is greedy in min(Q1, Q2).

Conservative loss of conservative Q-learning (CQL; as in the legacy code; `alpha` in the experiment's settings, 0 = off), added per network:

    alpha * mean_t [ logsumexp_a Q(h_t, a) - Q(h_t, a_t) ]

The bracket is -log softmax(Q(h_t, .))[a_t]: the autoregressive loss with Q as the logits. So the conservative loss pulls
softmax(Q) toward the clinicians' behaviour, and alpha sets how far the policy may move away from it.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import train
from .data import Split
from .model import CausalTransformer

GAMMA, TAU, LR, BATCH = 0.95, 0.8, 1e-3, 32


class DoubleQ(nn.Module):
    def __init__(self, alpha: float = 0.0, network=CausalTransformer, tau: float = TAU, **model_args):
        """network: the class of the two Q-networks (default the causal transformer; vaso.model.TransitionMLP is the
        earlier papers' per-step network). model_args go to it; none = its default size. tau: target update rate,
        target <- (1 - tau) target + tau online after every update (default TAU)."""
        super().__init__()
        self.alpha, self.tau = alpha, tau
        self.q1, self.q2 = network(**model_args), network(**model_args)
        self.t1, self.t2 = (copy.deepcopy(q).requires_grad_(False) for q in (self.q1, self.q2))

    def after_step(self):
        with torch.no_grad():
            for q, t in ((self.q1, self.t1), (self.q2, self.t2)):
                for p, tp in zip(q.parameters(), t.parameters()):
                    tp.mul_(1 - self.tau).add_(self.tau * p)

    def forward(self, states, actions):
        return torch.min(self.q1(states, actions), self.q2(states, actions))


def loss(model, batch):
    s, a, m = batch["states"], batch["actions"], batch["mask"]
    with torch.no_grad():
        v = torch.min(model.t1(s, a), model.t2(s, a)).max(dim=-1).values
        nxt = torch.cat([v[:, 1:], torch.zeros_like(v[:, :1])], dim=1)
        has_next = torch.cat([m[:, 1:], torch.zeros_like(m[:, :1])], dim=1)
        y = batch["reward"] + GAMMA * nxt * has_next
    total = 0.0
    for q_all in (model.q1(s, a), model.q2(s, a)):
        q = q_all.gather(-1, a[..., None]).squeeze(-1)
        total = total + F.mse_loss(q[m], y[m])
        if model.alpha > 0:
            total = total + model.alpha * (torch.logsumexp(q_all, dim=-1) - q)[m].mean()
    return total


def training_reward(ctx, spec) -> np.ndarray:
    """The reward column for this arm, (N, L) on the training patients.
    The auxiliary reward is standardised over training steps; lambda scales the terminal reward (-20 at death)."""
    tr = ctx.train
    if spec["reward"] in ("cd", "terminal", "cd_total"):
        return tr.rewards[spec["reward"]]
    aux = np.load(ctx.dir / spec["aux_from"] / "aux_train.npy")
    aux = np.where(tr.mask, (aux - aux[tr.mask].mean()) / aux[tr.mask].std(), 0.0).astype(np.float32)
    return aux + spec.get("lam", 0.0) * tr.rewards["terminal"]


@torch.no_grad()
def q_values(model, split, device, batch_size=256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(split), batch_size):
        s = torch.as_tensor(split.states[i:i + batch_size], device=device)
        a = torch.as_tensor(split.actions[i:i + batch_size], device=device)
        out.append(model(s, a).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def run(ctx, spec, run, seed) -> dict:
    torch.manual_seed(seed)
    model, tr = DoubleQ(alpha=float(spec.get("alpha", 0.0)), tau=spec.get("tau", TAU), **spec.get("model_args", {})), ctx.train
    if spec.get("init_from"):                                    # fine-tune arm: continue from the auxiliary-only model
        model.load_state_dict(torch.load(ctx.dir / spec["init_from"] / "model.pt"))
    data = Split(tr.patient_ids, tr.states, tr.actions, tr.mask, tr.died, {"reward": training_reward(ctx, spec)})
    info = train.fit(model, loss, data, None, device=ctx.device, seed=seed, epochs=spec["max_epochs"], lr=spec.get("lr", LR),
                     batch_size=BATCH, run=run)
    torch.save(model.state_dict(), run.dir / "model.pt")
    for name, split in ctx.splits.items():
        np.save(run.dir / f"q_{name}.npy", q_values(model, split, ctx.device))
    te, greedy = ctx.test, np.load(run.dir / "q_test.npy").argmax(-1)
    info["agreement_with_clinicians"] = float((greedy == te.actions)[te.mask].mean())
    info["greedy_action_counts"] = np.bincount(greedy[te.mask], minlength=10).tolist()
    q = np.load(run.dir / "q_test.npy").astype(np.float64)
    log_p = q - q.max(-1, keepdims=True) - np.log(np.exp(q - q.max(-1, keepdims=True)).sum(-1, keepdims=True))
    info["softmax_log_likelihood"] = float(np.take_along_axis(log_p, te.actions[..., None], -1)[..., 0][te.mask].mean())
    info["summary"] = (f"final loss {info['final_loss']:.3f}; greedy action matches the clinician on {info['agreement_with_clinicians']:.1%} of test steps; "
                       f"softmax(Q) log-likelihood of clinician actions {info['softmax_log_likelihood']:.2f}")
    return info
