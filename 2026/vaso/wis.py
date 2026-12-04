"""Weighted importance sampling, "version C" (the NeurIPS computation in the legacy is_block_discrete.py).

    rho_t = pi_model(a_t | h_t) / (pi_clin(a_t | h_t) + 1e-10)       a_t is the clinician's action
    rho_t <- clip(rho_t, lo, hi)                                     lo, hi: percentiles of all step ratios
    w_j   = clip(prod_t rho_t, lo, hi)                               one weight per trajectory, same bounds
    R_j   = sum_t r_t                                                undiscounted return
    V     = sum_j w_j R_j / sum_j w_j

The weights depend only on the two policies, so they are computed once and reused for every reward column.
"""
import numpy as np

EPS = 1e-10


def trajectory_weights(p_model, p_clin, mask, clip_pct=(0.5, 99.5)):
    """p_model, p_clin: (N, L) probabilities of the clinician's action; mask: (N, L) bool.

    Returns the trajectory weights (N,), the clipped step ratios (N, L) and the clip bounds (lo, hi).
    clip_pct=None turns clipping off; the weights are then scaled so the largest is 1 (WIS does not depend on the scale).
    """
    ratios = np.where(mask, p_model / (p_clin + EPS), 1.0).astype(np.float64)
    lo, hi = (0.0, np.inf) if clip_pct is None else np.percentile(ratios[mask], clip_pct)
    ratios = np.where(mask, np.clip(ratios, lo, hi), 1.0)
    if clip_pct is None:                       # no bounds to hold the product: work in logs, largest weight = 1
        with np.errstate(divide="ignore"):
            log_w = np.log(ratios).sum(axis=1)
        return np.exp(log_w - log_w.max()), ratios, (float(lo), float(hi))
    return np.clip(ratios.prod(axis=1), lo, hi), ratios, (float(lo), float(hi))


def wis(weights, returns) -> float:
    return float((weights * returns).sum() / weights.sum())


def evaluate(p_model, p_clin, mask, rewards: dict, clip_pct=(0.5, 99.5), n_boot=1000, seed=42) -> dict:
    """WIS for each reward column, with the clinicians' observed mean return, the difference, and its bootstrap
    95% interval (trajectories resampled; weights and clip bounds held fixed, as in the legacy code)."""
    w, ratios, (lo, hi) = trajectory_weights(p_model, p_clin, mask, clip_pct)
    n = len(w)
    step = ratios[mask]
    out = {"diagnostics": {
        "n_trajectories": n, "clip_lo": lo, "clip_hi": hi,
        "ess_frac": float(w.sum() ** 2 / (w ** 2).sum() / n),                  # Kish effective sample size / N
        "ess_frac_steps": float(step.sum() ** 2 / (step ** 2).sum() / len(step)),
        "max_weight_share": float(w.max() / w.sum()),
        "frac_at_lo": float(np.mean(w <= lo)), "frac_at_hi": float(np.mean(w >= hi)),
    }}
    draws = np.random.RandomState(seed).randint(0, n, size=(n_boot, n))        # same resamples for every column
    for name, r in rewards.items():
        R = np.where(mask, r, 0.0).sum(axis=1).astype(np.float64)
        boot = (w[draws] * R[draws]).sum(1) / w[draws].sum(1) - R[draws].mean(1)
        out[name] = {"clinician": float(R.mean()), "wis": wis(w, R), "diff": wis(w, R) - float(R.mean()),
                     "ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])]}
    return out
