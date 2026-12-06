"""Step 1: load the UCI diabetes data, clean it, label it, and split it by patient.

Put diabetic_data.csv and IDS_mapping.csv in a folder called "data" next to
this file, then run:  python3 01_load_and_split.py
Uses only Python's built-in tools, so there is nothing to install yet.
"""
import csv
import random
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SEED = 42  # same seed = same split every time


def death_or_hospice_codes(path):
    """Read the discharge table inside IDS_mapping.csv and find codes to remove."""
    codes = {}
    in_discharge_table = False
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            first = row[0].strip() if row else ""
            if first.endswith("_id"):  # a header line starts a new table
                in_discharge_table = first == "discharge_disposition_id"
            elif in_discharge_table and first.isdigit() and len(row) > 1:
                text = row[1].lower()
                if "expired" in text or "hospice" in text:
                    codes[first] = row[1].strip()
    if not codes:
        sys.exit("Found no death/hospice codes. Open IDS_mapping.csv and check its layout.")
    return codes


def main():
    for name in ("diabetic_data.csv", "IDS_mapping.csv"):
        if not (DATA / name).exists():
            sys.exit(f"Missing file: {DATA / name}")

    remove = death_or_hospice_codes(DATA / "IDS_mapping.csv")
    print("Removing stays with these discharge codes (check that they make sense):")
    for code, text in sorted(remove.items(), key=lambda item: int(item[0])):
        print(f"  {code}: {text}")

    with open(DATA / "diabetic_data.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("diabetic_data.csv has no rows.")

    needed = {"encounter_id", "patient_nbr", "readmitted", "discharge_disposition_id",
              "number_inpatient", "number_emergency"}
    missing = needed - set(rows[0])
    if missing:
        sys.exit(f"These columns are missing: {sorted(missing)}")

    answers = {r["readmitted"] for r in rows}
    if "<30" not in answers or not answers <= {"<30", ">30", "NO", "No"}:
        sys.exit(f"Unexpected values in readmitted: {sorted(answers)}")

    kept = [r for r in rows if r["discharge_disposition_id"].strip() not in remove]
    print(f"\nRows loaded: {len(rows):,}   removed: {len(rows) - len(kept):,}   kept: {len(kept):,}")

    # Split PATIENTS (not rows): 60% train, 20% validation, the rest test.
    patients = sorted({r["patient_nbr"] for r in kept})
    random.Random(SEED).shuffle(patients)
    train_end = int(0.6 * len(patients))
    valid_end = int(0.8 * len(patients))
    split_of = {}
    for i, patient in enumerate(patients):
        split_of[patient] = "train" if i < train_end else "valid" if i < valid_end else "test"

    for r in kept:
        # Blank out missing values. "None" (test not taken) is left as it is.
        for key, value in r.items():
            if value == "?":
                r[key] = ""
        r["y"] = 1 if r["readmitted"] == "<30" else 0
        has_history = int(r["number_inpatient"]) > 0 or int(r["number_emergency"]) > 0
        r["history_group"] = "history" if has_history else "no_recorded_history"
        r["split"] = split_of[r["patient_nbr"]]

    # One file per split, so you don't open the test file by accident.
    print(f"Unique patients: {len(patients):,}\n")
    for split in ("train", "valid", "test"):
        part = [r for r in kept if r["split"] == split]
        if not part:
            sys.exit(f"The {split} split is empty. Is the data file complete?")
        with open(DATA / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(part[0]))
            writer.writeheader()
            writer.writerows(part)
        n_patients = len({r["patient_nbr"] for r in part})
        no_history = sum(r["history_group"] == "no_recorded_history" for r in part)
        line = f"{split:5}  stays: {len(part):>7,}  patients: {n_patients:>7,}  no history: {no_history / len(part):.1%}"
        if split != "test":  # leave test results unseen until the end
            line += f"  returned <30 days: {sum(r['y'] for r in part) / len(part):.1%}"
        print(line)

    seen = {s: {p for p, v in split_of.items() if v == s} for s in ("train", "valid", "test")}
    assert not (seen["train"] & seen["valid"] or seen["train"] & seen["test"] or seen["valid"] & seen["test"])
    print("\nCheck passed: no patient is in more than one split.")


if __name__ == "__main__":
    main()
