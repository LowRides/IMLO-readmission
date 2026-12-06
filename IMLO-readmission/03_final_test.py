"""Step 3: apply the saved models and cutoffs, run the luck check, and make graphs.

Practice run on validation data (safe to repeat):   python 03_final_test.py
THE FINAL TEST (run once, after the code is fixed): python 03_final_test.py --final

Nothing is retrained and no cutoff is changed here.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluate import patient_groups, predict, summarize
from features import load

HERE = Path(__file__).resolve().parent
RESAMPLES = 2000
SEED = 42
VERSIONS = ["V1", "V2", "V3", "V2-group", "V3-group"]
COMPARISONS = [("V2", "V1"), ("V3", "V1"), ("V2-group", "V1"), ("V3-group", "V1"),
               ("V3", "V2"), ("V2-group", "V2"), ("V3-group", "V3"), ("V3-group", "V2-group")]


def bootstrap(patients, y, groups, alerts):
    """Redraw whole patients with repeats; return caught % and false-alarm % per draw."""
    ids, index = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(SEED)
    keys = [(v, g, m) for v in VERSIONS for g in groups for m in ("caught_pct", "false_alarm_pct")]
    draws = {key: np.empty(RESAMPLES) for key in keys}
    for i in range(RESAMPLES):
        times_drawn = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        weight = times_drawn[index]  # all of a patient's stays move together
        for group, mask in groups.items():
            for metric, label in (("caught_pct", 1), ("false_alarm_pct", 0)):
                rows = mask & (y == label)
                total = weight[rows].sum()
                for v in VERSIONS:
                    draws[(v, group, metric)][i] = 100 * weight[rows & alerts[v]].sum() / total
    return draws


def interval(values):
    return np.percentile(values, [2.5, 97.5])


def make_graph(table, group_names, title, path, plt):
    figure, axes = plt.subplots(1, len(group_names), figsize=(12, 4.5), sharey=True)
    for axis, group in zip(axes, group_names):
        rows = table[table["group"] == group].set_index("version").loc[VERSIONS]
        heights = rows["caught_pct"].to_numpy()
        errors = np.clip([heights - rows["caught_low"], rows["caught_high"] - heights], 0, None)
        axis.bar(range(len(VERSIONS)), heights, yerr=errors, capsize=4, color="#4C72B0")
        labels = [f"{v}\nFA {fa:.0f}%" for v, fa in zip(VERSIONS, rows["false_alarm_pct"])]
        axis.set_xticks(range(len(VERSIONS)), labels, fontsize=8)
        axis.set_title(group.replace("_", " "))
    axes[0].set_ylabel("Returners caught (%)")
    figure.suptitle(f"{title}\nFA = false-alarm rate; lines show 95% bootstrap intervals")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    final = "--final" in sys.argv[1:]
    out = HERE / "results" / ("final" if final else "practice")
    if final and (out / "results.csv").exists():
        sys.exit("The final test has already been run. Its results are in results/final/.")

    saved = joblib.load(HERE / "results" / "models.joblib")
    if "V3-group" not in saved["cutoffs"]:
        sys.exit("Run 02_train_models.py again first (V3-group cutoffs are missing).")
    data = load(HERE / "data" / ("test.csv" if final else "valid.csv"))
    y = data["y"].to_numpy()
    scores, alerts = predict(saved["models"], saved["cutoffs"], data)
    groups = patient_groups(data)
    draws = bootstrap(data["patient_nbr"].to_numpy(), y, groups, alerts)

    rows = []
    for group, mask in groups.items():
        for v in VERSIONS:
            row = summarize(v, group, mask, alerts[v], y, scores[v])
            row["caught_low"], row["caught_high"] = interval(draws[(v, group, "caught_pct")]).round(1)
            rows.append(row)
    table = pd.DataFrame(rows)

    differences = []
    for group, mask in groups.items():
        for new, old in COMPARISONS:
            for metric, label in (("caught_pct", 1), ("false_alarm_pct", 0)):
                part = mask & (y == label)
                seen = 100 * (alerts[new][part].mean() - alerts[old][part].mean())
                low, high = interval(draws[(new, group, metric)] - draws[(old, group, metric)])
                differences.append({
                    "group": group, "comparison": f"{new} minus {old}", "measure": metric,
                    "difference_points": round(seen, 1), "low": round(low, 1), "high": round(high, 1),
                    "interval_excludes_zero": bool(low > 0 or high < 0),
                })
    differences = pd.DataFrame(differences)

    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "results.csv", index=False)
    differences.to_csv(out / "differences.csv", index=False)

    print("FINAL TEST results" if final else "PRACTICE run on validation data (not final results)")
    print(table.to_string(index=False))
    print("\nDifferences in percentage points, with 95% bootstrap intervals")
    main_groups = ["everyone", "no_recorded_history", "history"]
    print(differences[differences["group"].isin(main_groups)].to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nGraphs skipped: matplotlib is not installed (.venv/bin/pip install matplotlib).")
    else:
        label = "Final test" if final else "PRACTICE (validation)"
        make_graph(table, main_groups, f"{label}: by recorded visit history",
                   out / "graph_history.png", plt)
        make_graph(table, ["age under 50", "age 50-69", "age 70+"], f"{label}: by age",
                   out / "graph_age.png", plt)
        print(f"\nGraphs saved in {out.relative_to(HERE)}/")


if __name__ == "__main__":
    main()
