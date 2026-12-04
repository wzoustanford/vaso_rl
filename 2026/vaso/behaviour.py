"""Clinician (behaviour) policy pi_clin for WIS: a model fit to clinician actions on all trajectories.

Three options, compared with numbers before one is fixed (plan.md 2.5):
  linear       multinomial logistic regression on the current state (the legacy estimator)
  dnn          small MLP on the current state
  transformer  the causal transformer on the history, trained with the autoregressive loss

Each returns a function split -> probabilities (N, L, n_actions).
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from . import data, train
from .irl import ar
from .model import CausalTransformer


class StateMLP(nn.Module):
    """Current state only; `actions` is accepted and ignored so it trains with the same loop and loss."""
    def __init__(self, n_features=17, n_actions=10, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, n_actions))

    def forward(self, states, actions):
        return self.net(states)


def fit_linear(fit_split):
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(fit_split.states[fit_split.mask],
                                                               fit_split.actions[fit_split.mask])

    def policy(split):
        p = np.full((*split.mask.shape, data.N_ACTIONS), 1e-10)     # an action never seen in fitting: 1e-10
        p[..., clf.classes_] = clf.predict_proba(split.states.reshape(-1, split.states.shape[-1])).reshape(
            *split.mask.shape, -1)
        return p / p.sum(-1, keepdims=True)
    return policy, {}


def fit_network(kind, fit_split, device, seed=43, run=None, hold_out=True, epochs=300, **model_args):
    """kind: "dnn" or "transformer". hold_out=True: 10% of the fitting patients are held out for early stopping (the
    earlier tabs). hold_out=False: every fitting patient is used for a fixed number of epochs, no early stopping."""
    torch.manual_seed(seed)
    model = StateMLP() if kind == "dnn" else CausalTransformer(**model_args)
    inner, held = data.split_off(fit_split, 0.1, seed) if hold_out else (fit_split, None)
    info = train.fit(model, ar.loss, inner, held, device=device, seed=seed, epochs=epochs, run=run)
    return (lambda split: np.exp(ar.log_policy(model, split, device))), info
