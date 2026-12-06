"""Step 2: train the three models and compare them on the validation set.

Run order: 01_load_and_split.py, 02_train_models.py, then 03_final_test.py --final
Libraries: pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2 (Python 3.12)

Run:  python 02_train_models.py
Reads data/train.csv and data/valid.csv only. It never opens test.csv.

1. Pick each model's settings with 5-fold cross-validation inside train.csv.
2. Retrain on all of train.csv.
3. Choose each alert cutoff on valid.csv at the same target false-alarm rate.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluate import GROUPED, HISTORY_GROUPS, patient_groups, summarize
from features import CATEGORICAL, HISTORY, NUMERIC, load

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TARGET_FALSE_ALARM_RATE = 0.20
SEED = 42

# Six settings for every model, so each gets the same amount of tuning.
LOGISTIC_SETTINGS = [{"C": c} for c in (0.001, 0.01, 0.1, 1, 10, 100)]
BOOSTING_SETTINGS = [
    {"learning_rate": rate, "max_leaf_nodes": leaves, "max_iter": trees}
    for rate, trees in ((0.03, 200), (0.05, 200), (0.1, 100))
    for leaves in (7, 15)
]


def build(kind, setting, numeric):
    prepare = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=50, sparse_output=False), CATEGORICAL),
    ])
    if kind == "logistic":
        model = LogisticRegression(max_iter=5000, **setting)
    else:
        # early_stopping=False: its built-in split would ignore which patient is which.
        model = HistGradientBoostingClassifier(min_samples_leaf=100, early_stopping=False,
                                               random_state=SEED, **setting)
    return Pipeline([("prepare", prepare), ("model", model)])


def cutoff_for(scores, y, max_false_alarms):
    """Alert when score > cutoff, allowing at most this many false alarms."""
    others = np.sort(scores[y == 0])[::-1]  # non-returners, highest score first
    if max_false_alarms >= len(others):
        return float("-inf")
    return float(others[max_false_alarms])


def caught_at_target(scores, y):
    cutoff = cutoff_for(scores, y, int(TARGET_FALSE_ALARM_RATE * (y == 0).sum()))
    return (scores[y == 1] > cutoff).mean()


def tune(kind, settings, numeric, train):
    X, y = train[numeric + CATEGORICAL], train["y"].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(X, y, groups=train["patient_nbr"]))
    tried = []
    for setting in settings:
        scores = []
        for fit_rows, check_rows in folds:
            pipe = build(kind, setting, numeric).fit(X.iloc[fit_rows], y[fit_rows])
            p = pipe.predict_proba(X.iloc[check_rows])[:, 1]
            scores.append(caught_at_target(p, y[check_rows]))
        tried.append((float(np.mean(scores)), setting))
        print(f"  {setting}  caught {np.mean(scores):.1%}")
    best_score, best = max(tried, key=lambda item: item[0])
    print(f"  chosen: {best}")
    return build(kind, best, numeric).fit(X, y), best


def main():
    train, valid = load(HERE / "data" / "train.csv"), load(HERE / "data" / "valid.csv")
    assert not set(train["patient_nbr"]) & set(valid["patient_nbr"]), "patient in both files"
    RESULTS.mkdir(exist_ok=True)

    versions = {
        "V1": ("logistic", LOGISTIC_SETTINGS, NUMERIC),
        "V2": ("logistic", LOGISTIC_SETTINGS, NUMERIC + HISTORY),
        "V3": ("boosting", BOOSTING_SETTINGS, NUMERIC + HISTORY),
    }
    y = valid["y"].to_numpy()
    allowed = int(TARGET_FALSE_ALARM_RATE * (y == 0).sum())
    models, chosen, scores, cutoffs, alerts = {}, {}, {}, {}, {}

    for name, (kind, settings, numeric) in versions.items():
        print(f"\n{name}: tuning on train.csv")
        models[name], chosen[name] = tune(kind, settings, numeric, train)
        scores[name] = models[name].predict_proba(valid[numeric + CATEGORICAL])[:, 1]
        cutoffs[name] = cutoff_for(scores[name], y, allowed)
        alerts[name] = scores[name] > cutoffs[name]

    # V2-group and V3-group: the same scores as V2 and V3, with one cutoff per
    # history group. Each group gets no more false alarms than V1 made in it.
    # (V3-group was added after seeing validation results, before any test run.)
    for name, base in GROUPED.items():
        scores[name] = scores[base]
        alerts[name] = np.zeros(len(valid), dtype=bool)
        cutoffs[name] = {}
        for group in HISTORY_GROUPS:
            mask = (valid["history_group"] == group).to_numpy()
            budget = int((alerts["V1"] & mask & (y == 0)).sum())
            cutoffs[name][group] = cutoff_for(scores[base][mask], y[mask], budget)
            alerts[name][mask] = scores[base][mask] > cutoffs[name][group]

    groups = patient_groups(valid)
    table = pd.DataFrame([
        summarize(version, group, mask, alerts[version], y, scores[version])
        for group, mask in groups.items() for version in alerts
    ])
    table.to_csv(RESULTS / "validation_results.csv", index=False)

    joblib.dump({"models": models, "cutoffs": cutoffs}, RESULTS / "models.joblib")
    (RESULTS / "settings.json").write_text(json.dumps({
        "target_false_alarm_rate": TARGET_FALSE_ALARM_RATE, "seed": SEED,
        "scikit_learn": sklearn.__version__, "chosen_settings": chosen, "cutoffs": cutoffs,
    }, indent=2))

    print("\nVALIDATION results (used to set cutoffs, so these are NOT final results)")
    print(table.to_string(index=False))
    print(f"\nSaved to {RESULTS.name}/. test.csv was not opened.")


if __name__ == "__main__":
    main()
