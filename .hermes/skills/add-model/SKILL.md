---
name: add-model
description: Add a new model class to the EGT309 pipeline the same way the existing three are built (BaseModel subclass, registry entry, config block), and test it.
version: 1.0.0
author: Group Oreo
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [python, scikit-learn, coding, egt309]
    related_skills: [debug-pipeline]
---

# Add a model to the EGT309 pipeline

## When to use

The user wants to try another classifier (for example ExtraTrees, SVM, XGBoost)
inside the existing pipeline so it is tuned, threshold-tuned and evaluated like
the others.

## Procedure

1. **Read the pattern first:** `src/models/base.py`, then
   `src/models/random_forest.py` as the template, then `_MODEL_CLASSES` in
   `src/models/__init__.py`, then the `models:` section of
   `src/config/config.yaml`.
2. **Create `src/models/<name>.py`** with one class that inherits `BaseModel`:
   - class attributes `name = "<name>"` and `needs_scaling` (True only for
     distance- or gradient-based models such as SVM or logistic regression);
   - `build_estimator()`: build the estimator from `self.defaults`, always pass
     `random_state=self.random_state` if the estimator accepts one, and use
     `class_weight="balanced"` unless the config sets it;
   - `native_importance()`: return a `pd.Series` indexed by feature name, or
     `None` if the model has no built-in importance;
   - Google-style docstrings explaining why this model suits the data.
3. **Register it** in `src/models/__init__.py`: import the class and add it to
   the `_MODEL_CLASSES` tuple (`MODEL_REGISTRY` is built from that tuple).
4. **Add a config block** under `models:` with `defaults:` and a small
   `search_space:` (each list 3 to 5 values). Do not add it to
   `models.enabled` unless the user asks.
5. **Test it alone, fast:** `bash run.sh --models <name> --no-tune`.
   It must finish with `Pipeline finished`.
6. **Report** the test-set recall, precision, F2 and PR-AUC from
   `saved_model/reports/summary.txt`, compared with the selected model, and
   suggest a commit message.

## Pitfalls

- Never use leaky columns as features (see AGENTS.md).
- If the estimator has no `class_weight`, say so and suggest
  `sample_weight` or leave imbalance to threshold tuning; do not add SMOTE by
  default (the repo's experiment showed it did not help).
- New dependencies need the user's approval and a `requirements.txt` update.

## Verification

`bash run.sh --models <name> --no-tune` succeeds and the new model
appears in `saved_model/reports/metrics.csv`.
