"""Clinician-designed reward, split into its components.

Same definition as the legacy `compute_outcome_reward_components` (integrated_data_pipeline_v3.py), computed on
raw (unscaled) values for one patient at a time. A patient with T hourly rows gives T-1 steps; step t looks ahead
to row min(t + k, T - 1).
"""
import numpy as np

COMPONENTS = ("base", "lactate", "mbp", "sofa", "norepinephrine", "mortality")
DEATH_PENALTY = -20.0


def reward_components(mbp, lactate, sofa, norepinephrine, died: bool) -> dict[str, np.ndarray]:
    """Each input is one patient's raw series of length T. Returns {component: array of length T-1}."""
    T = len(mbp)
    t = np.arange(T - 1)
    in4, in6 = np.minimum(t + 4, T - 1), np.minimum(t + 6, T - 1)
    r = {
        "base": np.ones(T - 1),                                                # +1 for every hour
        "lactate": 1.0 * (lactate[in6] < lactate[t]),                          # lactate lower 6 h later
        "mbp": 1.0 * ((mbp[t] < 65) & (mbp[in4] >= 65)),                       # MBP back to >= 65 within 4 h
        "sofa": 3.0 * (sofa[in6] < sofa[t]),                                   # SOFA lower 6 h later
        "norepinephrine": 1.0 * (norepinephrine[in4] < norepinephrine[t]),     # dose lower 4 h later
        "mortality": np.zeros(T - 1),
    }
    if died:
        r["mortality"][-1] = DEATH_PENALTY                                     # on the last step only
    return r


def named_rewards(c: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The reward columns used for training and evaluation, from the components.

    cd        dense clinician-designed part (no death penalty)
    terminal  death penalty only
    cd_total  cd + terminal: the "manual" reward of the earlier papers
    """
    cd = c["base"] + c["lactate"] + c["mbp"] + c["sofa"] + c["norepinephrine"]
    return {"cd": cd, "terminal": c["mortality"], "cd_total": cd + c["mortality"]}
