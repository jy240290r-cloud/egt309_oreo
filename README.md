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
| `src/evaluation.py` | Cassandra Violette (original); Yanoria Jhino (alert rate, baseline row, importance chart) | Test-set metrics, feature importance, plots, model selection |
| `src/main.py` | Cassandra Violette | Command-line entry point that runs the whole pipeline |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Yanoria Jhino (dev and pipeline); Cassandra Violette (agent stage and service, `.env` handling) | Docker images for the development environment (Jupyter), running the pipeline and the coding helper |
| `run.sh`, `.gitattributes`, `.vscode/` | Cassandra Violette | Runs the pipeline with a Python that has the project's packages; keeps shell scripts on Linux line endings; Git Bash terminal and run tasks in VS Code |
| `AGENTS.md`, `.hermes/skills/` | Cassandra Violette | Project context and the `/debug-pipeline` and `/add-model` skills for the Hermes coding helper |
| `agent/`, `.env.example` | Cassandra Violette | Coding helper setup guide, model settings, local Ollama model, agent container start-up script |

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
├── AGENTS.md                        # project context for the coding helper agent
├── .hermes/skills/                  # agent skills: /debug-pipeline, /add-model
├── agent/                           # agent setup guide, model settings, container start-up
├── Dockerfile                       # three images: dev (Jupyter), pipeline, agent
├── docker-compose.yml               # services: dev, pipeline, agent
├── .dockerignore                    # files kept out of the images
├── .env.example                     # template for your own .env (API key, never committed)
├── requirements.txt
└── run.sh                           # runs the pipeline with the default config
```

Do not add an `__init__.py` file inside `src/config/`. Python would then import that folder instead of `src/config.py`, and the pipeline would fail with an import error.

## How to Run

### Option 1: Docker (recommended)

Install Docker Desktop and make sure it is running. The `Dockerfile` builds three images from the same Python 3.11 base, so development, the pipeline and the coding helper use identical libraries:

| Service | Purpose | Command |
|---|---|---|
| `dev` | Development environment: Jupyter Lab, with the project folder linked in | `docker compose up --build` |
| `pipeline` | Runs the whole pipeline: ingestion, preprocessing, training, evaluation | `docker compose run --rm --build pipeline` |
| `agent` | Coding helper (Hermes Agent), with the project folder linked in | `docker compose run --rm --build agent` |

`pipeline` and `agent` are kept out of a plain `docker compose up`, which starts only `dev`. Each `docker compose run` starts its own container, so the pipeline and the agent can run at the same time in two terminals. See "Coding Helper Agent" below for the agent.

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
- `reports/metrics.csv`: test-set metrics for every model at the default and tuned thresholds, including `alert_rate` (the share of all readings flagged). The last row, `always_no_maintenance`, is a reference baseline that never raises an alert; it is not a candidate for selection
- `reports/feature_importance.csv`: permutation and native feature importance
- `reports/confusion_matrices.png`, `reports/pr_curves.png` and `reports/feature_importance.png` (permutation importance per model, with error bars)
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

The metrics follow from two facts about the data and one fact about the problem.

- **The classes are imbalanced (EDA finding 1).** 19.7% of readings need maintenance. A model that never raises an alert is already 80.3% accurate while catching no machines, so accuracy is reported for reference only and is never used to choose a model. All other metrics are for class 1 (maintenance required).
- **A missed machine costs more than a false alarm.** The problem statement asks for an alert system that minimises unscheduled downtime. A missed machine (false negative) can break down during a production run. A false alarm (false positive) costs one inspection.
- **The sensors cannot see every maintenance case (see "Why Recall Is Limited").** So the metric must not reward a model for flagging everything just to raise recall.

| Metric | What it measures | How we use it |
|---|---|---|
| Recall | Share of machines needing maintenance that we caught | Most important single number, because misses cause downtime |
| Precision | Share of alerts that were real | Kept above a floor of 0.45, so the maintenance team can trust the alerts |
| F2 | Combines recall and precision, counting recall twice as much | Picks each model's decision threshold and selects the best model |
| F1 | Weighs recall and precision equally | Hyperparameter search objective; reported for reference |
| PR-AUC | Precision and recall across all thresholds | Tie-breaker between models; more informative than ROC-AUC on imbalanced data |
| ROC-AUC | Ranking quality across all thresholds | Reported for reference |

F2 alone is not enough. Flagging every reading gives recall 1.0 and F2 of about 0.55, which is higher than any useful model. The precision floor (`threshold.min_precision: 0.45`) rejects those thresholds.

## Choice of Models

The choice of models comes from what the EDA found about the data:

- **The signal is two sharp thresholds (finding 5).** The maintenance rate jumps from about 14% to 100% when temperature goes above 90 °C, and from about 18% to 100% when vibration goes above 80 mm/s.
- **Three sensors carry no signal (finding 6).** Humidity, pressure and energy consumption have a flat maintenance rate across their whole range.
- **Temperature has 14% missing values and extreme outliers (findings 2 and 4).** The outliers are the overheating cases, so they are kept.
- **The classes are imbalanced (finding 1).**

We trained three models that handle these properties in different ways, from a simple, explainable baseline to two tree ensembles. Comparing them tests whether a more complex model finds signal that a simple one cannot. All three use `class_weight="balanced"`, which gives the 20% maintenance class the same total weight as the 80% majority, so the models do not simply predict "no maintenance".

### 1. Logistic Regression (baseline)
- **Why it suits the data:** once the EDA thresholds are given to it as the engineered flags `temp_over_90` and `vib_over_80`, the problem becomes almost linear, so a linear model should be enough. A linear model cannot learn a sudden jump from raw temperature by itself, which is why those flags were engineered.
- **Handles the useless sensors:** the L1/L2 penalty is tuned (`l1_ratio`). An L1-leaning penalty shrinks the coefficients of humidity, pressure and energy consumption towards zero, so the model ignores them, matching finding 6.
- **Explainable:** each feature has one coefficient. The two largest belong to `temp_over_90` and `vib_over_80`, which confirms the model learned the EDA rules.
- Features are standardised first, because the penalty depends on feature scale.

### 2. Random Forest
- **Why it suits the data:** decision trees split on "value > cut-off" rules, which is exactly the threshold behaviour in finding 5. The forest can find the 90 °C and 80 mm/s cut-offs from the raw readings without the engineered flags.
- **Robust to the outliers we kept:** a split depends only on which side of the cut-off a reading falls, so extreme temperatures do not distort the model the way they would distort a linear fit.
- **Checks for hidden interactions:** if combinations of sensors mattered (for example high temperature together with high humidity), a forest could find them where Logistic Regression could not.
- Averaging many trees reduces the overfitting of a single tree. No scaling is needed.

### 3. Histogram Gradient Boosting
- **Why it suits the data:** also tree-based, so it learns the same thresholds as the forest. It builds trees one after another, each correcting the readings the previous trees got wrong, which often finds weak patterns that a forest misses. It is the strongest test of whether there is any signal beyond the two thresholds.
- **Fast on 80,000 training rows:** it groups each feature into bins before splitting, so it trains in a fraction of the forest's time.
- It has no built-in feature importance, so permutation importance is used for it.

**What the comparison showed:** all three models ended up raising almost exactly the same alerts (see Results). The tree ensembles found nothing beyond the two thresholds and the missing-temperature pattern. This supports the EDA: the sensor signal is simple, and model complexity cannot add information that is not in the data.

## Hyperparameter Tuning

All tuning uses the training set only. The test set is not touched until evaluation.

Hyperparameter search
- `RandomizedSearchCV` with 5-fold `StratifiedKFold` cross-validation, scored on F1.
- Randomised search tries a fixed number of random combinations (20 per model), which is much faster than a full grid on 80,000 training rows while still covering the search space.
- Stratified folds keep the 80/20 class ratio in every fold, so every fold has enough maintenance cases to score fairly.
- The search spaces are set in `src/config/config.yaml`:

| Model | Hyperparameters searched |
|---|---|
| Logistic Regression | `C`, `l1_ratio` |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` |
| Histogram Gradient Boosting | `learning_rate`, `max_iter`, `max_leaf_nodes`, `max_depth`, `min_samples_leaf`, `l2_regularization` |

Decision-threshold tuning
- A classifier outputs a probability, and by default a reading is flagged when it is at least 0.5. On imbalanced data, 0.5 is not necessarily the best cut-off.
- Each model's threshold is tuned on out-of-fold probabilities: every training row is scored by a model that did not see it, so the threshold is not chosen on over-confident predictions.
- Thresholds from 0.05 to 0.95 are tried, and the one with the highest F2 (`threshold.beta: 2`) is kept, as long as its precision is at least 0.45 (`threshold.min_precision`).

How we chose the precision floor
- We compared floors from 0.20 to 0.80 (see "Why Recall Is Limited" for what each one flags):

| Precision floor | Recall | Precision | Share of readings flagged |
|---|---|---|---|
| 0.80 | about 0.41 | 0.85–1.00 | about 9% |
| **0.45 (chosen)** | **about 0.53** | **about 0.47** | **about 22%** |
| 0.30–0.35 | 0.56–0.63 | 0.32–0.39 | 28–38% |
| 0.20 | 0.92–0.98 | about 0.20 | 86–97% |

- 0.45 is the lowest floor where the extra alerts still carry real signal. Below it, the extra alerts are no better than picking readings at random.
- We also tried `beta` values of 2, 2.5 and 3. They produced the same alerts, so the precision floor, not beta, is what controls the trade-off.

Model selection
- The model with the highest test-set F2 at its tuned threshold is selected.
- Models within 0.005 F2 of each other are treated as tied and ranked by PR-AUC, then by shorter training time.

## Results

Results on the 20,000-row test set (3,939 maintenance cases), with tuning, seed 42, inside Docker, using `min_precision: 0.45`. The threshold each model picks is not shown, because each model gives only a few distinct probability values, so a range of thresholds produces exactly the same alerts. The alerts themselves are what matter.

| Model | Recall | Precision | F1 | F2 | PR-AUC | ROC-AUC | Training time |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.526 | 0.472 | 0.497 | 0.514 | 0.610 | 0.720 | about 40 s |
| **Random Forest (selected)** | 0.527 | 0.468 | 0.496 | 0.514 | 0.611 | 0.724 | about 285 s |
| Histogram Gradient Boosting | 0.526 | 0.472 | 0.497 | 0.514 | 0.553 | 0.720 | about 48 s |

For Logistic Regression and Histogram Gradient Boosting, the alerts are identical: 2,071 cases caught, 1,868 missed, 2,317 false alarms and 13,744 readings correctly not flagged. Random Forest differs by only a few readings.

### Why Random Forest was selected

**Why the three models tie.** All three score the same F2 (0.514) because they all learned the same rules from the data: the two EDA thresholds (temperature above 90 °C, vibration above 80 mm/s, finding 5) and the missing-temperature group (finding 2). Humidity, pressure and energy consumption carry no signal (finding 6), and the EDA found no time or machine patterns, so there is nothing extra for a more complex model to find. F2 alone cannot separate them.

**Why PR-AUC breaks the tie.** PR-AUC scores how well a model ranks readings across every threshold, not just at the one it picked. This matters for imbalanced data (finding 1), and it shows how much room the maintenance team would have if they later moved the threshold. Random Forest scores 0.611, Logistic Regression 0.610 and Histogram Gradient Boosting 0.553. The tuned boosting model gives only about three distinct probability values, so it cannot rank readings finely and its PR-AUC is lower. The forest averages many trees, so its probabilities are smoother and its ranking is slightly better.

**Why Random Forest suits this data:**
- **It learns the thresholds itself.** Trees split on "value > cut-off" rules, which is exactly the shape of finding 5. The forest does not depend on the engineered flags `temp_over_90` and `vib_over_80`, so it would still find the cut-offs if they moved slightly in new data. Logistic Regression only works because we gave it those flags.
- **It is not affected by the outliers we kept.** The extreme temperatures are the overheating cases (finding 4), so we did not remove them. A split only checks which side of the cut-off a reading falls on, so extreme values do not distort the model.
- **It handles the imputed temperatures.** 14% of temperatures are missing and were filled with the training median (finding 2). A tree can split on `temperature_missing` directly and treat those rows as their own group, which is where the extra recall above 40% comes from.
- **It would find interactions if they existed.** If a combination of sensors mattered, the forest could learn it where Logistic Regression could not. It found none, which confirms the EDA finding that each sensor acts on its own.

**Limitations of the choice.** The margin over Logistic Regression is very small (0.001 PR-AUC), and both raise almost the same alerts. Random Forest is also the slowest to train (about 285 s against about 40 s). If speed or explainability mattered more, Logistic Regression would be a reasonable choice too. We keep Random Forest because it reaches the same recall without depending on hand-made flags and ranks readings slightly better.

### How good are these results?

Recall of 0.527 and precision of 0.468 look modest, but they are strong for this data:

| Comparison | Recall | Precision | PR-AUC |
|---|---|---|---|
| Never alert (`always_no_maintenance`) | 0.000 | n/a | n/a |
| Random alerts on the same 22% of readings | about 0.22 | about 0.20 | 0.197 |
| **Random Forest (selected)** | **0.527** | **0.468** | **0.611** |

- **Much better than chance.** Flagging the same number of readings at random would catch only about 22% of cases, and only about 20% of alerts would be real. Our model catches about 2.4 times as many cases, and its alerts are right about 2.4 times as often. Its PR-AUC is about three times the random baseline of 0.197 (the maintenance rate).
- **Close to what the sensors allow.** Only about 40% of test maintenance cases (1,575 of 3,939) show any sign in the sensors. The model catches all of them with no false alarms. It also flags readings with a missing temperature, which adds about 500 more cases and brings recall to about 53%.
- **The rest cannot be caught usefully.** The remaining cases look like healthy readings, so catching more of them means flagging healthy machines at random (see "Why Recall Is Limited").

So the limit comes from the data, not the model. The model catches almost everything the sensors can show.

### What the models learned

The alerts fall into two groups:

| Group | Share of readings | Maintenance rate | Why it is flagged |
|---|---|---|---|
| Temperature above 90 °C or vibration above 80 mm/s | about 8% | 100% | The two EDA thresholds (finding 5) |
| Temperature reading missing | about 14% | about 18% | Overheating cannot be ruled out without a temperature reading |
| Everything else (not flagged) | about 78% | about 12% | Readings look normal |

- **The threshold group is caught perfectly.** All 1,575 test cases with temperature above 90 °C or vibration above 80 mm/s are caught with no false alarms.
- **The missing-temperature group is a sensible extra rule.** A machine whose temperature sensor gave no reading might be overheating, so the 0.45 floor flags it. About one in six of these readings needs maintenance, which costs about five inspections for each extra machine caught.
- **Temperature and vibration are the only important features.** Permutation importance is about 0.3 for temperature, about 0.1 for vibration and about zero for humidity, pressure and energy consumption, as the EDA predicted.
- **Accuracy is misleading.** The reference baseline `always_no_maintenance`, which never raises an alert, scores 80.3% accuracy with 0% recall. The models reach only 87–88% accuracy, and accuracy alone would rank the high-precision, low-recall setting best, even though it misses most failures.
- **The cost of the trade-off is visible.** `alert_rate` in `metrics.csv` shows the share of readings flagged: about 22% for all three models at the 0.45 floor, against 19.7% of readings that truly need maintenance.
- **The importance chart confirms the EDA.** `reports/feature_importance.png` shows temperature and vibration as the only features whose shuffling lowers the score, and humidity, pressure and energy consumption at zero.

## Why Recall Is Limited: Maintenance Cases with Normal Sensor Readings

The models catch about half of the maintenance cases. The other half are not missed because of the models: their sensor readings look exactly like readings from healthy machines.

**What the data shows:**
- **59% of maintenance cases have normal temperature and vibration** (11,708 of 19,697 readings). Their average temperature (73.6 °C), vibration (49.2 mm/s), humidity, pressure and energy consumption are the same as readings that do not need maintenance, to within a fraction of a unit.
- **The label comes from fields that are not sensor readings.** `maintenance_required` is 1 whenever `machine_status = 2` (failure), `anomaly_flag = 1` or `predicted_remaining_life < 20` (EDA finding 7). 79% of the normal-looking maintenance cases are machines already in failure status. These fields leak the answer, so they are excluded from the model.
- **The recorded failures do not show up in the sensors.** Readings labelled "Overheating" have the same average temperature as normal readings (74.8 °C against 75.0 °C), and only 5.5% of them are above 90 °C. Readings labelled "Vibration Issue" have normal vibration. Machines in failure status have the same sensor values as running machines.

So for most maintenance cases the dataset gives no sign in the sensors at that moment. A model can only learn from the information it has, and lowering the threshold to catch these readings just flags healthy-looking machines at random: the extra alerts are right only about 12–18% of the time, close to the 12.7% maintenance rate of all normal-looking readings.

This is why we stop at a precision floor of 0.45 instead of trying to catch every case. Catching about 92–98% of cases is possible, but only by flagging 86–97% of all readings, which would mean inspecting almost every machine every time.

## How the Results Could Be Improved

The main limit is the information in the data, so the most useful improvements add information rather than change the model:

- **Collect sensor history.** Each reading is currently judged on its own, and the EDA found consecutive readings to be independent. Real failures often build up gradually, so trends such as rising temperature over the last hour could warn earlier, if the data had them.
- **Add sensors that match the failure types.** Electrical faults and pressure drops do not show up in the current readings. Current, voltage or more precise pressure sensors might reveal them.
- **Use the maintenance logs.** `predicted_remaining_life` and `machine_status` are excluded because they leak the label in this dataset. If the company can provide the readings that came *before* a failure, a model could learn the early warning signs instead of the failure itself.
- **Fix the missing temperature readings.** 14% of readings have no temperature. Fixing the sensor or logging would remove the uncertain group, so fewer false alarms would be needed.
- **Tune for the threshold that is actually used.** The search is scored on F1 at threshold 0.5, so every candidate scores about the same (0.5785) and the search cannot tell them apart. A threshold-independent score such as PR-AUC (`tuning.scoring: average_precision`) may pick better hyperparameters.
- **Agree real costs with the company.** The 0.45 floor assumes a missed failure costs about five times an inspection. With real costs, the floor in `config.yaml` can be set to match.

## Coding Helper Agent (Hermes)

The project includes a coding and debugging helper built on [Hermes Agent](https://hermes-agent.nousresearch.com/docs) (open source, MIT). It reads the project, runs the pipeline, finds the cause of errors and proposes fixes, asking before risky commands. Full setup and usage: `agent/README.md`.

### What it does
1. **Debugger:** `/debug-pipeline` reproduces an error with a fast run, finds the root cause, makes the smallest fix and re-runs to prove it.
2. **Coding assistant:** `/add-model` adds a new model the same way as the existing three (`BaseModel` subclass, registry entry, config block), then tests it.
3. **Code explainer:** explains any file or function in plain words.
4. **Pipeline runner:** runs the pipeline through `bash run.sh` and explains the results.

### How it is set up for this project
- **`AGENTS.md`** is loaded automatically at the start of every session. It gives the agent the project layout, the fast test command (`bash run.sh --models logistic_regression --no-tune`, about 10–20 s), our rules (never use the leaky derived columns, keep settings in `config.yaml`, use the test set once, explain before editing) and the problems we already hit.
- **`.hermes/skills/`** holds the two project skills. Run `hermes skills trust` once in the project folder so they load.
- **Model:** `nvidia/nemotron-3-ultra-550b-a55b:free` on OpenRouter. It runs on the provider's servers, so it works on laptops without a GPU. Each person uses their own free OpenRouter key.
- **Local fallback:** a local Ollama model (`egt309-coder`, built from `agent/ollama/Modelfile`) can be added with `hermes fallback add`, so Hermes switches to it when OpenRouter is unavailable.
- **Safety:** approvals are set to manual (`hermes config set approvals.mode manual`), so the agent asks before risky commands such as installing packages or deleting files. API keys are never stored in the repo.

### Running it
**On your computer:** install Hermes, run `hermes setup` (choose OpenRouter, paste your key), set the model with `hermes model`, then run `hermes skills trust` and `hermes` in the project folder. Step-by-step instructions are in `agent/README.md`.

**In Docker:**
1. Copy `.env.example` to `.env` in the project folder and put your key in it: `OPENROUTER_API_KEY=sk-or-...`. `.env` is ignored by git and by Docker builds, so the key is never committed or built into an image.
2. Run `docker compose run --rm --build agent`. The first build takes several minutes, because the official Hermes installer downloads its own Python and tools (Hermes cannot be installed with pip).
3. The `agent` image is built from the same base as the pipeline, so the agent tests code with exactly the pipeline's Python and libraries. The project folder is linked in, so its fixes are saved to your files.

Each container start applies the project's settings from `agent/hermes-config.docker.yaml`, so a model changed during a chat resets on the next start.

### What we learned from testing it
- **It works best through `run.sh`.** At first the agent ran `python` directly, which was its own Python without our libraries, and tried to install them without asking. We added a "Which Python to use" rule to `AGENTS.md` and switched approvals to manual; after that it ran the pipeline cleanly.
- **Free models have limits.** Each step of the agent (read a file, run a command) is a separate request, so the free daily limit on OpenRouter can run out after an afternoon of use. Adding credit raises the limit; `qwen/qwen3-coder:free` was also removed during the project, which is why the default model changed.
- **The local model is for explanations only.** The 8B local model takes about 20 s per step on a laptop CPU and could not produce the tool calls Hermes needs, so it cannot run commands. Agentic debugging needs the hosted model.
- **A person stays in charge.** The agent proposes changes; a team member reviews every change before it is committed.