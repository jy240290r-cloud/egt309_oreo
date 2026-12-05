# AGENTS.md: guide for coding agents working on this repo

This file is read automatically by Hermes Agent (and other coding agents) when
they are started inside this repository. It tells the agent what the project
is, how to run and check it, and which rules to follow.

## What this project is

EGT309 group project (Group Oreo). A machine learning pipeline that predicts
`maintenance_required` (1 = the machine needs maintenance) from factory sensor
readings, so maintenance can be scheduled before a breakdown.

- Data: `data/proj_machine_readings.csv`, 100,000 readings from 50 machines,
  about 20% positive.
- Pipeline: CSV -> SQLite -> stratified 80/20 split -> preprocessing ->
  3 models (logistic regression, random forest, histogram gradient boosting) ->
  hyperparameter search + decision-threshold tuning on training data ->
  one evaluation on the test set -> best model saved.

## Layout

| Path | What it does |
|---|---|
| `src/main.py` | Entry point. Parses command-line flags, runs the whole pipeline |
| `src/config.py` | Loads `src/config/config.yaml`, applies overrides, validates |
| `src/config/config.yaml` | Every path, seed, threshold and hyperparameter |
| `src/data_ingestion.py` | CSV -> SQLite -> DataFrame |
| `src/preprocessing.py` | Cleaning and feature-engineering transformers, stratified split |
| `src/models/` | One class per model, all inheriting `BaseModel` in `base.py`; `MODEL_REGISTRY` in `__init__.py` |
| `src/trainer.py` | `RandomizedSearchCV`, out-of-fold threshold tuning, saving with joblib |
| `src/evaluation.py` | Test metrics, feature importance, plots, model selection, report |
| `experiments/` | One-off experiments, not part of `run.sh` |
| `eda.ipynb` | Exploratory data analysis |
| `saved_model/` | Generated models and reports (git-ignored, never edit by hand) |

## How to run and check

Run from the project root.

| Purpose | Command | Time |
|---|---|---|
| Fast check after a change (use this first) | `bash run.sh --models logistic_regression --no-tune` | ~10-20 s |
| All models, no tuning | `bash run.sh --no-tune` | ~2-5 min |
| Full pipeline (what the README describes) | `bash run.sh` | 10-20+ min |
| Leakage demo only | `bash run.sh --feature-set all --no-tune` | ~1 min |

- A successful run ends with the log line `Pipeline finished. Best model: ...`
  and writes `saved_model/reports/summary.txt`.
- Never start the full tuned run to test a small change: use the fast check.
- Every run overwrites `saved_model/`. Tell the user after a test run that the
  full pipeline must be re-run before submitting.

## Which Python to use

Always run the pipeline through `bash run.sh`: it picks a Python that has the
project's packages and prints `Using <path>` at the start.

Do not run `python src/main.py` directly from the agent's terminal. There,
`python` is often the agent's own Python, which does not have pandas,
scikit-learn or PyYAML, so the run fails with `ModuleNotFoundError`. That is
not a bug in the project.

If `run.sh` reports that no Python with the required packages was found, stop
and tell the user. Do not install packages yourself.

## Rules for changes

1. **Explain before editing.** Say which file you will change and why, and wait
   for the user to agree. Each `.py` file has an owner (see the table in
   `README.md`); teammates are marked on code they wrote.
2. **Settings belong in `config.yaml`.** Never hard-code a path, threshold, seed
   or hyperparameter in Python. Read it from `cfg`.
3. **Keep the style.** Google-style docstrings (Args / Returns / Raises),
   type hints, `logging` instead of `print` in `src/`, small functions.
4. **No data leakage.**
   - Do not add `machine_status`, `anomaly_flag`, `predicted_remaining_life`,
     `failure_type` or `downtime_risk` as features. They reproduce the target
     exactly (`feature_set: all` exists only to demonstrate this).
   - Anything fitted on data (imputers, scalers, resamplers, thresholds) must be
     fitted on training data only, inside the pipeline or CV folds.
   - The test set is used once, in `evaluation.py`.
5. **Verify every fix.** After a change, run the fast check and show the last
   lines of output. Do not say a bug is fixed until the run succeeds.
6. **Do not** delete files, rewrite git history, push, change `requirements.txt`,
   or install packages (`pip install`, `uv`, `conda`) without asking first.
7. **Syntax-check** changed files with the same Python `run.sh` printed, e.g.
   `<that python> -m py_compile src/<file>.py`.

## Known pitfalls (check these first when debugging)

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError` / `load_config` missing | An `__init__.py` was added in `src/config/`, so Python imports the folder instead of `config.py` | Delete that `__init__.py` |
| `invalid option namepipefail` from `run.sh` | Windows CRLF line endings | `.gitattributes` forces LF; convert the file to LF |
| `no Python with the required packages was found` from `run.sh` | Packages not installed, or PowerShell's `bash` started WSL | Tell the user: install with `pip install -r requirements.txt`, run from Git Bash |
| `ModuleNotFoundError` after `python src/main.py` | The agent's own Python was used, not the project's | Re-run with `bash run.sh ...` (see "Which Python to use"); do not install packages |
| `NotImplementedError` | A model or method is still a stub | Implement it, or run with `--models` listing finished models |
| Scores near 1.0 | Leaky columns are in the features (`feature_set: all`) | Use `feature_set: sensors_only` |
| `No threshold reached min_precision` warning | Precision floor too high for that model | Lower `threshold.min_precision` or accept the 0.5 fallback |

## Domain facts (so results are interpreted correctly)

- Only about 40% of maintenance cases are visible in the sensors (temperature
  above 90 °C or |vibration| above 80 mm/s). The rest look like healthy machines,
  so recall above ~0.5 can only be bought with many false alarms. This is a limit
  of the data, not a bug.
- Negative vibration values are sign errors (fixed with `abs()`); missing
  temperatures are imputed with the training median plus a `temperature_missing` flag.
- Model selection: highest F2 at each model's tuned threshold; ties within 0.005
  are broken by PR-AUC, then training time.
