"""The one architecture used by every method: a causal transformer over a patient's hourly steps.

Step t is one token built from the state at hour t and the action taken at hour t-1. With the causal attention
mask, the output at step t depends on states 1..t and actions 1..t-1 only: the history h_t. It never sees the
action at hour t or anything later.

The output has one value per action. What it means depends on the objective that trains it:
action logits z(h_t, .) for the autoregressive loss, rewards r(h_t, .) for reward learning, Q(h_t, .) for Q-learning.
"""
import torch
import torch.nn as nn


class CausalTransformer(nn.Module):
    def __init__(self, n_features=17, n_actions=10, width=64, layers=2, heads=4, ff=128, dropout=0.1, max_steps=120):
        super().__init__()
        self.n_actions = n_actions
        self.state_in = nn.Linear(n_features, width)
        self.prev_action = nn.Embedding(n_actions + 1, width)        # last index: "no previous action" (first hour)
        self.position = nn.Embedding(max_steps, width)
        layer = nn.TransformerEncoderLayer(width, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.out = nn.Linear(width, n_actions)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """states (N, L, n_features), actions (N, L) -> (N, L, n_actions).

        `actions` are the actions taken at each step. The shift by one hour happens here, so a caller cannot
        leak the current action into its own prediction. Padding sits at the end of a sequence, so the causal
        mask already keeps it out of every real step.
        """
        N, L, _ = states.shape
        start = torch.full((N, 1), self.n_actions, dtype=torch.long, device=states.device)
        prev = torch.cat([start, actions[:, :-1]], dim=1)
        x = self.state_in(states) + self.prev_action(prev) + self.position(torch.arange(L, device=states.device))
        future = torch.triu(torch.ones(L, L, dtype=torch.bool, device=states.device), diagonal=1)
        return self.out(self.encoder(x, mask=future))


class TransitionMLP(nn.Module):
    """Q-network of the workshop paper and the earlier submissions (their Table 9; legacy DualBlockDiscreteQNetwork):
    Q(s_t, a) from the current state and one action, [state, one-hot action] -> 128 -> 128 -> 64 -> 1 with ReLU,
    Xavier-uniform weights, PyTorch's default biases. It sees no history: `actions` (the logged actions) is accepted
    and ignored, so it trains with the same loss and loop. Output: Q(s_t, a) for every action a, (N, L, n_actions)."""

    def __init__(self, n_features=17, n_actions=10, hidden=(128, 128, 64)):
        super().__init__()
        self.n_actions = n_actions
        dims, layers = (n_features + n_actions, *hidden), []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Linear(dims[-1], 1))
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        N, L, F = states.shape
        one_hot = torch.eye(self.n_actions, device=states.device).expand(N, L, -1, -1)
        x = torch.cat([states[:, :, None, :].expand(N, L, self.n_actions, F), one_hot], dim=-1)
        return self.net(x).squeeze(-1)
