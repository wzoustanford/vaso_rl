"""Load the two cohorts as padded per-patient sequences.

Train: every patient in the eICU + MIMIC-IV file. Validation and test: the UPMC file, split 50/50 by patient with
the legacy call (sklearn `train_test_split`, seed 42), so the test patients are the same as in the earlier papers.

A patient with T hourly rows gives T-1 steps (state_t, action_t, reward_t), as in the legacy pipeline; the last
row is used only by the reward look-ahead.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .rewards import named_rewards, reward_components

STATE_FEATURES = ["time_hour", "mbp", "lactate", "bun", "creatinine", "fluid", "total_fluid", "uo_h", "ventil",
                  "rrt", "sofa", "cortico", "height", "weight", "ethnicity", "age", "gender"]
CATEGORIES = {"ethnicity": ["black", "other/unknown", "white"], "gender": ["F", "M"]}   # sorted, as legacy
VP2_BINS, VP2_MAX = 5, 0.5
N_ACTIONS = 2 * VP2_BINS            # vasopressin on/off x norepinephrine bin
MAX_STEPS = 120
SEED = 42


@dataclass
class Split:
    """N patients, padded to L = MAX_STEPS steps. Padded positions have mask False and zeros elsewhere."""
    patient_ids: np.ndarray           # (N,)
    states: np.ndarray                # (N, L, 17) float32, standardised with the training mean and std
    actions: np.ndarray               # (N, L) int64 in 0..9
    mask: np.ndarray                  # (N, L) bool
    died: np.ndarray                  # (N,) bool
    rewards: dict[str, np.ndarray]    # name -> (N, L) float32: "cd", "terminal", "cd_total", and the components

    def __len__(self):
        return len(self.patient_ids)

    def subset(self, keep: np.ndarray) -> "Split":
        """The patients selected by a boolean array, e.g. `split.subset(~split.died)` for survivors."""
        return Split(self.patient_ids[keep], self.states[keep], self.actions[keep], self.mask[keep],
                     self.died[keep], {k: v[keep] for k, v in self.rewards.items()})


def split_off(split: Split, frac: float, seed: int = SEED) -> tuple[Split, Split]:
    """Hold out a random fraction of the patients: returns (rest, held out)."""
    held = np.zeros(len(split), bool)
    held[np.random.default_rng(seed).permutation(len(split))[:int(round(frac * len(split)))]] = True
    return split.subset(~held), split.subset(held)


def merge(a: Split, b: Split) -> Split:
    return Split(*(np.concatenate([getattr(a, f), getattr(b, f)]) for f in ("patient_ids", "states", "actions", "mask", "died")),
                 {k: np.concatenate([a.rewards[k], b.rewards[k]]) for k in a.rewards})


def discretise_actions(vasopressin: np.ndarray, norepinephrine: np.ndarray) -> np.ndarray:
    """action = vasopressin * 5 + norepinephrine bin; 5 equal bins on [0, 0.5], larger doses in the top bin.

    Each lower edge belongs to the bin above it. The edges are rounded: np.linspace stores 0.3 as 0.30000000000000004,
    so before 2026-12-04 (and in the earlier papers' code) a dose of exactly 0.3 fell in [0.2, 0.3) instead of [0.3, 0.4).
    A missing dose or a vasopressin value other than 0 or 1 raises ValueError."""
    vasopressin, norepinephrine = np.asarray(vasopressin), np.asarray(norepinephrine, dtype=float)
    if np.isnan(norepinephrine).any():
        raise ValueError("missing norepinephrine dose")
    if not np.isin(vasopressin, (0, 1)).all():
        raise ValueError("vasopressin must be 0 or 1")
    edges = np.round(np.linspace(0, VP2_MAX, VP2_BINS + 1), 10)
    vp2_bin = np.clip(np.digitize(np.clip(norepinephrine, 0, VP2_MAX), edges) - 1, 0, VP2_BINS - 1)
    return vasopressin.astype(int) * VP2_BINS + vp2_bin


def read_patients(path: str) -> dict:
    """One record per patient, rows in file order: raw states, discrete actions, death flag, rewards."""
    df = pd.read_csv(path)
    for col, values in CATEGORIES.items():
        df[col] = df[col].astype(str).map({v: i for i, v in enumerate(values)})
    assert not df[STATE_FEATURES + ["action_vaso", "norepinephrine", "death"]].isna().any().any(), "missing values"
    patients = {}
    for pid, g in df.groupby("subject_id", sort=False):
        if len(g) < 2:
            continue
        norepi, died = g["norepinephrine"].to_numpy(float), bool(g["death"].iloc[-1])
        comps = reward_components(g["mbp"].to_numpy(float), g["lactate"].to_numpy(float),
                                  g["sofa"].to_numpy(float), norepi, died)
        patients[pid] = {
            "states": g[STATE_FEATURES].to_numpy(np.float32)[:-1],
            "actions": discretise_actions(g["action_vaso"].to_numpy(), norepi)[:-1],
            "died": died,
            "rewards": {**comps, **named_rewards(comps)},
        }
    return patients


def build_split(patients: dict, ids, mean: np.ndarray, std: np.ndarray) -> Split:
    n, L = len(ids), MAX_STEPS
    states = np.zeros((n, L, len(STATE_FEATURES)), np.float32)
    actions, mask = np.zeros((n, L), np.int64), np.zeros((n, L), bool)
    names = next(iter(patients.values()))["rewards"].keys()
    rewards = {k: np.zeros((n, L), np.float32) for k in names}
    for i, pid in enumerate(ids):
        p = patients[pid]
        T = len(p["actions"])
        states[i, :T], actions[i, :T], mask[i, :T] = (p["states"] - mean) / std, p["actions"], True
        for k in names:
            rewards[k][i, :T] = p["rewards"][k]
    return Split(np.asarray(ids), states, actions, mask, np.array([patients[pid]["died"] for pid in ids]), rewards)


def load(train_path: str, eval_path: str) -> tuple[Split, Split, Split]:
    """Returns (train, val, test). The scaler is fit on training steps only."""
    train_p, eval_p = read_patients(train_path), read_patients(eval_path)
    train_steps = np.concatenate([p["states"] for p in train_p.values()])
    mean, std = train_steps.mean(0), train_steps.std(0)
    std[std == 0] = 1.0
    val_ids, test_ids = train_test_split(np.array(list(eval_p)), test_size=0.5, random_state=SEED)
    return (build_split(train_p, list(train_p), mean, std), build_split(eval_p, val_ids, mean, std),
            build_split(eval_p, test_ids, mean, std))
