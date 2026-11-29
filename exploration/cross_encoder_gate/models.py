"""Cross-encoder gate, step 3: do tree models on all the features beat the single best one?

Same questions, features, outcomes and table as analyse.py (rows built from collect.py's
files). Each model scores every question only from models trained on the other folds
(5-fold, repeated 20 times with reshuffled folds, scores averaged), so its curve is as fair
as a single feature's. Two targets:

- **fix:** classify `needs_ce` (LateOn misses, the cross-encoder answers); send the highest
  chance of a fix first.
- **gain:** regress the cross-encoder's effect (+1 fix, −1 break, 0 otherwise); send the
  highest expected gain first, so likely breaks are kept back too.

Models: logistic regression, random forest, XGBoost; all on every feature. The single
feature `neg_lateon_close` (documents within 2/64 of LateOn's best) is the line to beat.
Feature importances (forest impurity, XGBoost gain) are averaged over all fits.

Run from the repo root (after collect.py):
    uv run python exploration/cross_encoder_gate/models.py
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from analyse import FEATURES, FOLDS, RATES, REPEATS, curve_line, load_rows
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

Factory = Callable[[float], BaseEstimator]


def classifiers() -> dict[str, Factory]:
    """Build the classifiers for the fix target, each from the class weight of the positives.

    Returns:
        Model name to a factory taking the positive class weight (negatives / positives).
    """
    return {
        "logistic": lambda _: make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "random forest": lambda _: RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=0,
            n_jobs=-1,
        ),
        "xgboost": lambda weight: XGBClassifier(
            n_estimators=200,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=weight,
            random_state=0,
            n_jobs=4,
        ),
    }


def regressors() -> dict[str, Factory]:
    """Build the regressors for the gain target.

    Returns:
        Model name to a factory (the argument is unused).
    """
    return {
        "ridge": lambda _: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random forest": lambda _: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=0, n_jobs=-1
        ),
        "xgboost": lambda _: XGBRegressor(
            n_estimators=200,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=0,
            n_jobs=4,
        ),
    }


def importances(model: BaseEstimator) -> np.ndarray | None:
    """Read a fitted tree model's feature importances.

    Args:
        model: A fitted model.

    Returns:
        One importance per feature, or None for a model without them.
    """
    values = getattr(model, "feature_importances_", None)

    return None if values is None else np.asarray(values, dtype=float)


def cross_validated(
    rows: pd.DataFrame, factory: Factory, target: str
) -> tuple[np.ndarray, np.ndarray | None]:
    """Score every question from models trained on the other folds, averaged over repeats.

    Args:
        rows: The questions.
        factory: Builds a fresh model.
        target: "fix" (classify) or "gain" (regress).

    Returns:
        One uncertainty per question (low = send first) and the mean feature importances.
    """
    x = rows[list(FEATURES)].to_numpy(dtype=float)
    fix = rows["fix_ans"].to_numpy(dtype=int)
    y = fix if target == "fix" else fix - rows["break_ans"].to_numpy(dtype=int)
    weight = float((fix == 0).sum() / max(fix.sum(), 1))
    total = np.zeros(len(rows))
    summed = np.zeros(len(FEATURES))
    fits = 0
    for seed in range(REPEATS):
        if target == "fix":
            splits = StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(x, fix)
        else:
            splits = KFold(FOLDS, shuffle=True, random_state=seed).split(x)
        for train, test in splits:
            model = factory(weight)
            model.fit(x[train], y[train])
            if target == "fix":
                total[test] += model.predict_proba(x[test])[:, 1]
            else:
                total[test] += model.predict(x[test])
            values = importances(model)
            if values is not None:
                summed += values
                fits += 1

    return -total / REPEATS, (summed / fits if fits else None)


def main() -> None:
    """Fit every model on both targets and print their curves and the importances."""
    rows = load_rows()
    header = " | ".join(f"send {int(100 * r)}%" for r in RATES)
    never, always = 100 * rows["late_ans"].mean(), 100 * rows["ce_ans"].mean()
    print(f"questions: {len(rows)}; fixes {int(rows['fix_ans'].sum())}, ", end="")
    print(f"breaks {int(rows['break_ans'].sum())}; never {never:.1f}%, always {always:.1f}%\n")
    print("answered@5 / strict@5 (fixes caught+ breaks caught−) per send rate\n")
    print(f"| Gate | AUC (fix) | {header} |")
    print("|---|--:|" + "--:|" * len(RATES))
    print(curve_line(rows, "single feature: neg_lateon_close", rows["neg_lateon_close"].to_numpy()))

    found: dict[str, np.ndarray] = {}
    for target, models in (("fix", classifiers()), ("gain", regressors())):
        for name, factory in models.items():
            uncertainty, importance = cross_validated(rows, factory, target)
            print(curve_line(rows, f"{name}, target {target}", uncertainty))
            if importance is not None:
                found[f"{name}, {target}"] = importance

    print("\nfeature importances (mean over all fits)\n")
    table = pd.DataFrame(found, index=list(FEATURES)).round(3)
    print(table.sort_values(table.columns[0], ascending=False).to_string())


if __name__ == "__main__":
    main()
