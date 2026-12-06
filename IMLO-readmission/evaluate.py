"""Shared scoring, so validation and the final test are measured the same way."""
import numpy as np
from sklearn.metrics import roc_auc_score

from features import CATEGORICAL, HISTORY, NUMERIC, age_group

COLUMNS = {
    "V1": NUMERIC + CATEGORICAL,
    "V2": NUMERIC + HISTORY + CATEGORICAL,
    "V3": NUMERIC + HISTORY + CATEGORICAL,
}
HISTORY_GROUPS = ("no_recorded_history", "history")
GROUPED = {"V2-group": "V2", "V3-group": "V3"}  # same scores, two cutoffs


def predict(models, cutoffs, data):
    """Return each version's risk scores and True/False alerts."""
    scores, alerts = {}, {}
    for name, columns in COLUMNS.items():
        scores[name] = models[name].predict_proba(data[columns])[:, 1]
        alerts[name] = scores[name] > cutoffs[name]
    for name, base in GROUPED.items():
        scores[name] = scores[base]
        alerts[name] = np.zeros(len(data), dtype=bool)
        for group in HISTORY_GROUPS:
            mask = (data["history_group"] == group).to_numpy()
            alerts[name][mask] = scores[base][mask] > cutoffs[name][group]
    return scores, alerts


def patient_groups(data):
    groups = {"everyone": np.ones(len(data), dtype=bool)}
    for group in HISTORY_GROUPS:
        groups[group] = (data["history_group"] == group).to_numpy()
    ages = age_group(data).to_numpy()
    for group in ("under 50", "50-69", "70+"):
        groups[f"age {group}"] = ages == group
    return groups


def summarize(version, group_name, mask, alerts, y, scores):
    returners = int((y[mask] == 1).sum())
    others = int((y[mask] == 0).sum())
    caught = int((alerts & mask & (y == 1)).sum())
    false_alarms = int((alerts & mask & (y == 0)).sum())
    return {
        "version": version, "group": group_name,
        "returners": returners, "caught": caught,
        "caught_pct": round(100 * caught / returners, 1) if returners else None,
        "non_returners": others, "false_alarms": false_alarms,
        "false_alarm_pct": round(100 * false_alarms / others, 1) if others else None,
        "auc": round(roc_auc_score(y[mask], scores[mask]), 3) if returners and others else None,
    }
