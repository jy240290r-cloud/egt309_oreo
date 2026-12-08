# EGT309 Project – Group Oreo

## Group Members
- Cassandra Violette
- Chia Jia Yi
- Yanoria Jhino

## Who Wrote Which File

| File | Author | Purpose |
|---|---|---|
| `eda.ipynb` | Cassandra Violette | Exploratory data analysis and cleaning decisions |
| `src/config.py` | Chia Jia Yi | Loads `config.yaml`, applies command-line overrides, validates settings |
| `src/data_ingestion.py` | Chia Jia Yi | Loads the CSV into SQLite and reads it back with SQL |
| `src/preprocessing.py` | Chia Jia Yi | Cleaning and feature engineering transformers, stratified train/test split |
| `src/models/base.py`, `src/models/__init__.py` | Chia Jia Yi | Shared model base class and model registry |
| `src/models/logistic_regression.py` | Chia Jia Yi | Model 1: Logistic Regression |
| `src/models/random_forest.py` | Cassandra Violette | Model 2: Random Forest |
| `src/models/hist_gradient_boosting.py` | Yanoria Jhino | Model 3: Histogram Gradient Boosting |
| `src/trainer.py` | Cassandra Violette | Hyperparameter search, threshold tuning, saving models |
| `src/evaluation.py` | Cassandra Violette | Test-set metrics, feature importance, plots, model selection |
| `src/main.py` | Cassandra Violette | Command-line entry point that runs the whole pipeline |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Yanoria Jhino | Docker images for the development environment (Jupyter) and for running the pipeline |

## Project Structure

```
egt309_oreo/
├── data/proj_machine_readings.csv   # raw dataset
├── eda.ipynb                        # exploratory data analysis
├── src/
│   ├── config/config.yaml           # every path, threshold, seed and hyperparameter
│   ├── config.py                    # config loader
│   ├── data_ingestion.py            # CSV -> SQLite -> DataFrame
│   ├── preprocessing.py             # cleaning, feature engineering, split
│   ├── models/                      # one file per model, sharing base.py
│   ├── trainer.py                   # tuning, threshold tuning, saving
│   ├── evaluation.py                # metrics, importance, plots, selection
│   └── main.py                      # runs the pipeline
├── saved_model/                     # trained models and reports (generated, not committed)
├── Dockerfile                       # two images: dev (Jupyter) and pipeline
├── docker-compose.yml               # services: dev, pipeline
├── .dockerignore                    # files kept out of the pipeline image
├── requirements.txt
└── run.sh                           # runs the pipeline with the default config
```

Do not add an `__init__.py` file inside `src/config/`. Python would then import that folder instead of `src/config.py`, and the pipeline would fail with an import error.

## How to Run

### Option 1: Docker (recommended)

Install Docker Desktop and make sure it is running. The `Dockerfile` builds two images from the same Python 3.11 base, so development and the pipeline use identical libraries:

| Service | Purpose | Command |
|---|---|---|
| `dev` | Development environment: Jupyter Lab, with the project folder linked in | `docker compose up --build` |
| `pipeline` | Runs the whole pipeline: ingestion, preprocessing, training, evaluation | `docker compose run --rm --build pipeline` |

**Development environment.** Run `docker compose up --build`, then open the `http://127.0.0.1:8888/lab?token=...` link printed in the terminal. The project folder is linked into the container, so changes are saved to your own files. Stop it with `Ctrl+C`, then `docker compose down`.

**Running the pipeline.** Run:
```
docker compose run --rm --build pipeline
```
The code is copied into the image, so the run does not depend on anything installed on your computer. Only `saved_model/` is linked to your folder, so the trained models (`*.joblib`) and the `reports/` folder appear there when the run finishes. A full run with tuning takes a long time, mostly for Random Forest. Extra arguments go to `run.sh`, for example a quick check without tuning:
```
docker compose run --rm --build pipeline --no-tune
```
See "Useful options" below for all arguments.

### Option 2: Local Python

```
pip install -r requirements.txt
bash run.sh
```
On Windows, run `bash run.sh` from Git Bash, not PowerShell. The project's VS Code settings open Git Bash as the default terminal.

The Docker images use Python 3.11, which is the version the project is tested with. Newer local Python versions may not work: on one Windows laptop with Python 3.15, Windows Smart App Control blocked a SciPy file that scikit-learn needs, and the run failed. Docker avoids this.

### Useful options

Extra arguments are passed on to `src/main.py`:

| Command | What it does |
|---|---|
| `bash run.sh` | Full run: all three models with tuning |
| `bash run.sh --no-tune` | Quick run with the config defaults, no hyperparameter search |
| `bash run.sh --models random_forest` | Train only the listed models |
| `bash run.sh --seed 7` | Use a different random seed |
| `bash run.sh --rebuild-db` | Rebuild the SQLite database from the CSV |
| `bash run.sh --feature-set all --no-tune` | Leakage demonstration only (includes the derived columns) |

The same runs are available in VS Code under `Ctrl+Shift+P` → **Tasks: Run Task**.

All other settings, such as thresholds, search spaces and the precision floor, are changed in `src/config/config.yaml`.

### Outputs

Each run writes to `saved_model/`:
- `<model>.joblib`: the fitted pipeline with its tuned threshold, one file per model
- `reports/metrics.csv`: test-set metrics for every model at the default and tuned thresholds
- `reports/feature_importance.csv`: permutation and native feature importance
- `reports/confusion_matrices.png` and `reports/pr_curves.png`
- `reports/summary.txt`: settings, results and the selected model

## Pipeline Overview

1. **Ingestion** (`data_ingestion.py`): the CSV is written to a SQLite table once, then loaded with a SQL query.
2. **Split** (`preprocessing.py`): identifiers and the leaky derived columns are dropped, then the data is split 80/20, stratified on `maintenance_required` so both sets keep the 80/20 class ratio.
3. **Preprocessing**: all cleaning runs inside a scikit-learn `Pipeline`, so it is fitted on training data only, separately in every cross-validation fold:
   - fix negative vibration with `abs()`
   - impute missing temperature with the training median and add `temperature_missing`
   - add the threshold flags `temp_over_90` and `vib_over_80`
   - Logistic Regression also scales the features with `StandardScaler`
4. **Training** (`trainer.py`): hyperparameter search, then decision-threshold tuning, on the training set only.
5. **Evaluation** (`evaluation.py`): the test set is used once to score every model, compute feature importance, draw plots and select the best model.

## Summary of Key EDA Findings

The dataset has 100,000 sensor readings from 50 machines, one reading per minute from 1 Jan 2025 to 11 Mar 2025. No duplicate rows were found.

1. The target is imbalanced (80 / 20).
   About 80.3% of readings do not need maintenance and 19.7% do. A model that always predicts "no maintenance" would already be 80% accurate, so accuracy is not a useful metric for this problem (see Choice of Metrics).

2. Temperature has 14% missing values (14,000 rows).
   - That is too many rows to drop, so the values are imputed.
   - The missing rate is the same for both target classes and for all machines, so the values appear to be missing at random.
   - We impute with the median. The mean (75.03) and median (75.09) are almost the same because the distribution is symmetric, but the median is not affected by the extreme overheating values, which we keep.
   - KNN imputation was not used because temperature is not correlated with any other sensor.
   - The imputation is fitted on the training set only, to avoid data leakage.

3. Vibration has 6.7% negative values, which are invalid.
   A vibration level cannot be negative. When the sign is flipped, the negative values have the same distribution and the same maintenance rate as the positive values. Values below -80 also behave exactly like values above +80 (100% need maintenance). We concluded these are sign errors and fixed them with abs().

4. Outliers are kept on purpose.
   The IQR rule flags 649 temperature outliers, but these high readings are exactly the overheating cases the alert system needs to catch. Removing them would remove the signal.

5. Temperature and vibration work like thresholds.
   - The maintenance rate stays at about 14% for temperatures up to 90 °C, then jumps to 100% above 90 °C.
   - Vibration stays at about 18% up to 80 mm/s, then jumps to 100% above 80 mm/s.

6. Humidity, pressure, energy consumption, time and machine ID carry almost no signal.
   - Humidity, pressure and energy consumption are evenly spread across their range, and the maintenance rate barely changes across them.
   - The maintenance rate is flat across hour of day, day of week and machine.
   - Consecutive readings from the same machine are independent, so rolling-window and lag features were not useful.

7. The derived columns leak the target.
   maintenance_required is exactly 1 when machine_status = 2 (failure), anomaly_flag = 1, or predicted_remaining_life < 20. This rule matches all 100,000 rows. failure_type and downtime_risk carry the same information.
   These columns are produced by the same logic as the label, or only exist after the machine has failed, so we exclude them from the model features. A quick model that used them scored a perfect 1.0, which shows the leakage rather than any real predictive ability.

8. Sensors alone can only catch part of the maintenance cases.
   Only about 41–45% of maintenance cases show up in the sensor readings (overheating or high vibration). The rest are machines that had already failed or had low remaining life, and these cannot be seen from the sensors at that moment. A quick sensor-only Random Forest reached about 86% precision but only 42% recall. This is a limit of the data, not of the model.

## Feature Engineering

vibration_abs
- How: absolute value of vibration.
- Why: fixes the invalid negative readings (sign errors), so a -95 reading is correctly treated as high vibration (95).

temperature_missing
- How: 1 if temperature was missing, otherwise 0.
- Why: tells the model which temperature values were imputed and not real, so it can rely on vibration for those rows.

temp_over_90
- How: 1 if temperature is above 90 °C, otherwise 0.
- Why: the maintenance rate jumps from about 14% to 100% above 90 °C. A linear model like Logistic Regression cannot learn a sudden jump on its own, so this flag lets it capture the threshold.

vib_over_80
- How: 1 if vibration_abs is above 80 mm/s, otherwise 0.
- Why: same reason. The maintenance rate jumps from about 18% to 100% above 80 mm/s.

The thresholds (90 and 80) were taken from the bin tables in the EDA, where the maintenance rate jumps to 100%.

Features we tested and dropped:
- Rolling means and lag features: no information, because readings are independent over time.
- Temperature deviation from each machine's median: no extra information, because all machines behave the same.
- Hour and day of week: no information.

These were compared using mutual information with the target (Section 7 of eda.ipynb).

## Choice of Metrics

Because the data is 80 / 20 imbalanced, accuracy is not used to judge the models. Predicting "no maintenance" for every reading already scores 80.3% while catching zero machines. Accuracy is still reported, for reference only. All other metrics are for class 1 (maintenance required).

Recall
It measures how many of the machines that really needed maintenance we caught. A missed machine (false negative) leads to unscheduled downtime, which is the main thing the company wants to prevent.

Precision
It measures how many of the alerts we raised were real. Too many false alarms waste the maintenance team's time and make them stop trusting the alerts.

F2 (main selection metric)
F2 combines recall and precision but counts recall twice as much as precision. This matches the problem: a missed maintenance case costs more than a false alarm. Unlike recall alone, it cannot be maximised by flagging every machine.

F1
It weighs recall and precision equally. It is used as the hyperparameter search objective and reported alongside F2.

PR-AUC and ROC-AUC
These measure performance across all decision thresholds, so models can be compared independently of the threshold chosen. PR-AUC is more informative than ROC-AUC on imbalanced data, so it is used as the tie-breaker when models score almost the same F2.

## Choice of Models

We trained three models that work in different ways, from a simple linear baseline to two tree ensembles. All three use `class_weight="balanced"`, which gives more weight to the rarer "maintenance required" class, so the models do not simply favour the 80% majority.

### 1. Logistic Regression (baseline)
- Simple, fast and interpretable: each feature gets one coefficient that shows how much it pushes the prediction.
- A linear model cannot learn a sudden jump on its own, which is why the `temp_over_90` and `vib_over_80` flags were engineered (see Feature Engineering).
- Features are standardised first, because the coefficients and the regularisation depend on feature scale.
- Both the regularisation strength `C` and the L1/L2 mix `l1_ratio` are tuned. The EDA found that humidity, pressure and energy consumption carry no signal. An L1-leaning penalty can shrink their coefficients close to zero, which acts as automatic feature selection. The `saga` solver is used because it is the only one that supports every `l1_ratio`.

### 2. Random Forest
- Built from decision trees, which split on "value > cut-off" rules. This is exactly the threshold behaviour of temperature and vibration found in the EDA, so the forest can learn it directly.
- Trees are robust to outliers. This matters because the extreme temperature readings are kept on purpose: they are the overheating cases.
- Averaging many trees reduces the overfitting a single decision tree tends to have.
- No scaling is needed, because tree splits do not depend on feature scale.

### 3. Histogram Gradient Boosting
- Also tree-based, so it can learn the same thresholds as the random forest.
- Boosting builds trees one after another, each one focusing on the readings the previous trees got wrong. A random forest builds its trees independently. Comparing the two shows whether this sequential correction helps on our data.
- The "histogram" version groups each feature's values into bins before splitting, so it trains quickly on 100,000 rows.
- It has no built-in feature importance, so permutation importance is used for it (see Evaluation).

## Hyperparameter Tuning

All tuning uses the training set only. The test set is not touched until evaluation.

Hyperparameter search
- `RandomizedSearchCV` with 5-fold `StratifiedKFold` cross-validation, scored on F1.
- Randomised search was chosen over grid search because it tries a fixed number of random combinations (20 per model), which is much faster on 80,000 training rows while still covering the whole search space. When a search space has fewer than 20 combinations, all of them are tried.
- Stratified folds keep the 80/20 class ratio in every fold, so no fold has too few maintenance cases to score fairly.
- The search spaces are set in `src/config/config.yaml`:

| Model | Hyperparameters searched |
|---|---|
| Logistic Regression | `C`, `l1_ratio` |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` |
| Histogram Gradient Boosting | `learning_rate`, `max_iter`, `max_leaf_nodes`, `max_depth`, `min_samples_leaf`, `l2_regularization` |

Decision-threshold tuning
- A classifier outputs a probability, and by default a reading is flagged when the probability is at least 0.5. That default is not necessarily the best cut-off for an imbalanced problem.
- After the search, each model's threshold is tuned on out-of-fold probabilities: every training row is scored by a model that did not see it, so the threshold is not chosen on over-confident predictions.
- Thresholds from 0.05 to 0.95 are tried, and the one with the highest F2 is kept.
- Any threshold with precision below 0.8 (`threshold.min_precision`) is rejected. Without this floor, the search lowered the threshold until the model flagged about 60% of all readings, which would not be a usable alert system.

Model selection
- The model with the highest test-set F2 at its tuned threshold is selected.
- Models within 0.005 F2 of each other are treated as tied and ranked by PR-AUC, then by shorter training time.

## Results

Results on the 20,000-row test set (3,939 maintenance cases), from a full run with tuning on 29 Nov 2026, seed 42, inside Docker. Each model is shown at its tuned threshold.

| Model | Threshold | Recall | Precision | F1 | F2 | PR-AUC | ROC-AUC | Training time |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.47 | 0.412 | 0.875 | 0.560 | 0.461 | 0.610 | 0.720 | 65 s |
| **Random Forest (selected)** | 0.46 | 0.408 | 0.928 | 0.567 | 0.459 | 0.611 | 0.724 | 381 s |
| Histogram Gradient Boosting | 0.48 | 0.400 | 1.000 | 0.571 | 0.454 | 0.553 | 0.720 | 61 s |

Confusion matrices at the tuned thresholds:

| Model | Caught (TP) | Missed (FN) | False alarms (FP) | Correctly not flagged (TN) |
|---|---|---|---|---|
| Logistic Regression | 1,624 | 2,315 | 233 | 15,828 |
| Random Forest | 1,607 | 2,332 | 125 | 15,936 |
| Histogram Gradient Boosting | 1,575 | 2,364 | 0 | 16,061 |

### Why Random Forest was selected

Logistic Regression has the highest F2 (0.4610), but Random Forest is within the 0.005 tie tolerance (0.4595). The two are treated as tied, and the tie is broken by PR-AUC, where Random Forest is slightly higher (0.611 against 0.610). Histogram Gradient Boosting (0.4544) is outside the tolerance.

The differences between the three models are very small. Random Forest raises about half as many false alarms as Logistic Regression (125 against 233) while catching almost as many cases (1,607 against 1,624), which suits an alert system that the maintenance team needs to trust. Its drawback is training time: about six times slower than the other two models.

### Key observations

- **All three models catch about 40% of maintenance cases, with high precision.** This matches the EDA (finding 8): only about 41–45% of maintenance cases are visible in the sensor readings, as overheating above 90 °C or vibration above 80 mm/s. The remaining cases are machines that had already failed or had low remaining life, which the sensors cannot show at that moment. This is a limit of the data, not of the models.
- **The models learned the two EDA rules.** At the default 0.5 threshold, Logistic Regression and Histogram Gradient Boosting give identical predictions: 1,575 cases caught and 0 false alarms. These 1,575 cases are the readings above the temperature or vibration threshold. Tuning the threshold slightly lower lets Logistic Regression and Random Forest catch a few more cases, at the cost of some false alarms.
- **A simple model is nearly as good as the tree ensembles.** The signal in the sensors is essentially two thresholds. Once those are given to Logistic Regression as the engineered flags, a more complex model has little extra to learn.
- **Temperature and vibration are the only important features.** Permutation importance (`reports/feature_importance.csv`) is about 0.3 for temperature and about 0.1 for vibration, and about zero for humidity, pressure and energy consumption, as the EDA predicted. Logistic Regression gives its two largest coefficients to `temp_over_90` and `vib_over_80`, while the L1 penalty shrinks the uninformative sensors close to zero.
- **Accuracy is misleading here.** The models reach 87–88% accuracy, only 7–8 points above the 80% a model would get by never predicting maintenance.
- **The precision floor matters.** Earlier runs used a 0.25 floor, which pushed recall up to about 0.76 but flagged about 61% of all readings. Raising it to 0.8 keeps the alerts trustworthy.

## Coding Helper Agent (Hermes)

The repo is set up for Hermes Agent as a coding and debugging helper. Hermes reads
`AGENTS.md` for project context and provides two project skills: `/debug-pipeline`
and `/add-model`. Default model: `nvidia/nemotron-3-ultra-550b-a55b:free` via
OpenRouter (each user needs their own free key), with a local Ollama option.
Setup and usage: see `agent/README.md`.