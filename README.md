# IMLO-readmission

Fall IMLO 2026 project code. Everything is in the [`IMLO-readmission/`](IMLO-readmission/) folder.

See [`IMLO-readmission/README.md`](IMLO-readmission/README.md) for setup, how to reproduce the results, and what each file does.

Run the scripts from inside that folder:

    cd IMLO-readmission
    pip install -r requirements.txt
    python 01_load_and_split.py
    python 02_train_models.py
    python 03_final_test.py --final
