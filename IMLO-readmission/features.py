"""Shared data preparation, so Step 2 and the final test treat data the same way."""
import pandas as pd

NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_diagnoses"]
CATEGORICAL = ["age", "gender", "admission_type_id", "discharge_disposition_id",
               "admission_source_id", "medical_specialty", "diag_1", "diag_2", "diag_3",
               "max_glu_serum", "A1Cresult", "insulin", "change", "diabetesMed"]
HISTORY = ["number_inpatient", "number_emergency"]


def diagnosis_group(code):
    """Turn hundreds of ICD-9 diagnosis codes into a few broad groups."""
    if code == "":
        return "missing"
    if code.startswith(("V", "E")):
        return "other"
    number = int(float(code))
    if number == 250:
        return "diabetes"
    if 390 <= number <= 459 or number == 785:
        return "circulatory"
    if 460 <= number <= 519 or number == 786:
        return "respiratory"
    if 520 <= number <= 579 or number == 787:
        return "digestive"
    if 580 <= number <= 629 or number == 788:
        return "genitourinary"
    if 710 <= number <= 739:
        return "musculoskeletal"
    if 800 <= number <= 999:
        return "injury"
    if 140 <= number <= 239:
        return "neoplasm"
    return "other"


def load(path):
    # Read everything as text first, so "None" (test not taken) is not treated as missing.
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in ["diag_1", "diag_2", "diag_3"]:
        data[column] = data[column].map(diagnosis_group)
    for column in CATEGORICAL:
        data[column] = data[column].replace("", "missing")
    for column in NUMERIC + HISTORY + ["y"]:
        data[column] = pd.to_numeric(data[column])
    return data


def age_group(data):
    start = data["age"].str.extract(r"\[(\d+)")[0].astype(int)
    return pd.cut(start, [-1, 49, 69, 200], labels=["under 50", "50-69", "70+"]).astype(str)
