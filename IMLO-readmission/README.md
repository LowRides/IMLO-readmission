# Readmission alerts: who gains and who loses when visit history is added

Code for our Fall IMLO 2026 project. We predict whether a hospital stay for a patient with diabetes is followed by a return within 30 days, and compare who gets flagged when prior inpatient and ER visit counts are added to the model.

## Data

UCI Machine Learning Repository, *Diabetes 130-US Hospitals for Years 1999-2008* (Clore et al., 2014), https://doi.org/10.24432/C5230J, licensed CC BY 4.0. The two original files are included in `data/`:

- `data/diabetic_data.csv` (101,766 stays)
- `data/IDS_mapping.csv` (code tables)

The data is de-identified and public. No private data or credentials are in this repository.

## Setup

Python 3.12 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the results

Run the scripts in order from the repository folder:

```bash
python 01_load_and_split.py        # clean, label, split by patient (no libraries needed)
python 02_train_models.py          # tune, train, set cutoffs on validation (about 2-5 minutes)
python 03_final_test.py --final    # one run on the held-out test set
```

`03_final_test.py --final` stops if `results/final/results.csv` already exists, so the test set is scored once. To rerun it from scratch, delete `results/final/` first. Running `03_final_test.py` without `--final` makes a practice run on the validation set and writes to `results/practice/`.

With the fixed seed (42), a fresh run gives the same split and the same numbers as the files in `results/`. We checked this on December 6, 2026 with scikit-learn 1.9.1, pandas 3.0.5 and numpy 2.5.3.

## What each file does

| File | Purpose |
| --- | --- |
| `01_load_and_split.py` | Removes stays that ended in death or hospice (discharge codes 11, 13, 14, 19, 20, 21), labels `readmitted == "<30"` as a return, and splits patients 60/20/20 into train, validation and test so no patient appears in two splits. Writes `data/train.csv`, `data/valid.csv`, `data/test.csv`. |
| `features.py` | Column lists and shared preparation (diagnosis code grouping, age groups). |
| `evaluate.py` | Shared scoring: alerts from cutoffs, catch rate, false-alarm rate, AUC, and patient groups. |
| `02_train_models.py` | Tunes each model with 5-fold cross-validation grouped by patient (6 settings each), retrains on all training data, and sets alert cutoffs on validation at a 20% false-alarm rate. Never opens the test set. |
| `03_final_test.py` | Scores the test set once, computes 95% bootstrap intervals (2,000 draws, resampled by patient), and draws the graphs. |

## Model versions

| Version | Model | Inputs | Cutoff |
| --- | --- | --- | --- |
| V1 | Logistic regression | Current stay only | One cutoff |
| V2 | Logistic regression | Current stay + prior inpatient and ER visits | One cutoff |
| V3 | Gradient-boosted trees (`HistGradientBoostingClassifier`) | Same as V2 | One cutoff |
| V2-group | Same scores as V2 | Same as V2 | Separate cutoffs for patients with and without recorded history |
| V3-group | Same scores as V3 | Same as V2 | Separate cutoffs for patients with and without recorded history |

V3-group was added after looking at validation results and before the test set was scored.

## Outputs

| File | Contents |
| --- | --- |
| `results/settings.json` | Chosen settings, cutoffs, seed and library version |
| `results/validation_results.csv` | Validation results (used to set cutoffs, so not final) |
| `results/final/results.csv` | Final test results by version and group, with 95% intervals |
| `results/final/differences.csv` | Differences between versions, in percentage points, with 95% intervals |
| `results/final/graph_history.png` | Returns caught by recorded visit history |
| `results/final/graph_age.png` | Returns caught by age group |

`results/models.joblib` and the split CSVs are created when you run the scripts and are not stored in the repository.

## AI use

Claude (Anthropic) suggested the topic and the sharper question, wrote the project plan, searched for similar work, wrote the code, installed libraries, ran the training and test, suggested V3-group, and wrote this README. The full AI-use note is at the end of the report.
