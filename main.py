import os
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


ACTIONS = ["Mens E-Mail", "Womens E-Mail", "No E-Mail"]
SUBMISSION_COLS = ["p_mens_email", "p_womens_email", "p_no_email"]


def get_project_paths() -> Tuple[str, str]:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    return data_dir, results_dir


def load_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    return pd.read_csv(train_path), pd.read_csv(test_path)


def build_policy(
    data: pd.DataFrame,
    base_mens: float,
    base_womens: float,
    base_none: float,
    boost: float,
) -> np.ndarray:
    """Строит стохастическую политику с персонализацией по mens/womens."""
    n = len(data)
    probs = np.zeros((n, 3))

    probs[:, 0] = base_mens
    probs[:, 1] = base_womens
    probs[:, 2] = base_none

    mens_mask = data["mens"] == 1
    womens_mask = data["womens"] == 1
    both_mask = mens_mask & womens_mask

    only_mens = mens_mask & ~womens_mask
    probs[only_mens, 0] += boost
    probs[only_mens, 1] -= boost * 0.5
    probs[only_mens, 2] -= boost * 0.5

    only_womens = womens_mask & ~mens_mask
    probs[only_womens, 1] += boost
    probs[only_womens, 0] -= boost * 0.5
    probs[only_womens, 2] -= boost * 0.5

    if both_mask.sum() > 0:
        history_median = data["history"].median()
        high_history = data["history"] > history_median

        high_both = both_mask & high_history
        probs[high_both, 0] += boost * 0.7
        probs[high_both, 1] -= boost * 0.35
        probs[high_both, 2] -= boost * 0.35

        low_both = both_mask & ~high_history
        probs[low_both, 1] += boost * 0.7
        probs[low_both, 0] -= boost * 0.35
        probs[low_both, 2] -= boost * 0.35

    probs = np.clip(probs, 0.01, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)

    return probs


def compute_snips(data: pd.DataFrame, probs: np.ndarray) -> float:
    actions = data["segment"].values
    rewards = data["visit"].values.astype(float)
    action_to_idx = {a: i for i, a in enumerate(ACTIONS)}
    mu = 1.0 / 3.0

    w, wr = [], []
    for i in range(len(data)):
        idx = action_to_idx[actions[i]]
        wi = probs[i, idx] / mu
        w.append(wi)
        wr.append(wi * rewards[i])

    v_snips = np.sum(wr) / np.sum(w)

    static_values = {}
    for a in ACTIONS:
        mask = actions == a
        static_values[a] = rewards[mask].mean() if mask.sum() > 0 else 0.0
    v_best_static = max(static_values.values())

    return v_snips - v_best_static


def tune_params(train: pd.DataFrame) -> Tuple[float, float, float, float]:
    """Подбор параметров политики по 3-fold CV."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    base_mens_grid = [0.40, 0.45, 0.50, 0.55, 0.60]
    boost_grid = [0.20, 0.30, 0.40, 0.50]

    best_score = -1e9
    best_params = None

    for base_mens in base_mens_grid:
        for boost in boost_grid:
            base_womens = (1.0 - base_mens) * 0.6
            base_none = (1.0 - base_mens) * 0.4

            fold_scores = []
            for _, val_idx in skf.split(train, train["segment"]):
                val_fold = train.iloc[val_idx]
                probs = build_policy(val_fold, base_mens, base_womens, base_none, boost)
                score = compute_snips(val_fold, probs)
                fold_scores.append(score)

            mean_score = np.mean(fold_scores)
            if mean_score > best_score:
                best_score = mean_score
                best_params = (base_mens, boost)

    best_mens, best_boost = best_params
    best_womens = (1.0 - best_mens) * 0.6
    best_none = (1.0 - best_mens) * 0.4

    return best_mens, best_womens, best_none, best_boost


def create_submission(
    ids: np.ndarray,
    policy_probs: np.ndarray,
    results_dir: str,
) -> None:
    submission = pd.DataFrame({
        "id": ids,
        "p_mens_email": policy_probs[:, 0],
        "p_womens_email": policy_probs[:, 1],
        "p_no_email": policy_probs[:, 2],
    })

    probs_sum = submission[SUBMISSION_COLS].sum(axis=1)
    submission[SUBMISSION_COLS] = submission[SUBMISSION_COLS].div(probs_sum, axis=0)

    out_path = os.path.join(results_dir, "submission.csv")
    submission.to_csv(out_path, index=False)


def main():
    data_dir, results_dir = get_project_paths()
    train, test = load_data(data_dir)

    best_mens, best_womens, best_none, best_boost = tune_params(train)

    train_probs = build_policy(train, best_mens, best_womens, best_none, best_boost)
    train_score = compute_snips(train, train_probs)

    test_probs = build_policy(test, best_mens, best_womens, best_none, best_boost)
    create_submission(test["id"].values, test_probs, results_dir)

    print(f"Train SNIPS score: {train_score:.6f}")


if __name__ == "__main__":
    main()