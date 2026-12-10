---
name: run-pipeline
description: Run the EGT309 maintenance pipeline with one fixed command and report the results from summary.txt, without reading any source code first.
version: 1.0.0
author: Group Oreo
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [pipeline, run, results, egt309]
    related_skills: [debug-pipeline]
---

# Run the EGT309 pipeline

## When to use

The user asks to run the pipeline, re-run it, check that it works, or see the
latest results. Not for fixing errors (use `/debug-pipeline` for that).

## Rules (these keep the run fast)

- **Do not read source files, list folders or search the code before running.**
  Everything needed is in this skill.
- Run **exactly one** command from the table, from the project root.
- Do not change any file. Do not install anything.

## Step 1: pick the command from the user's words

| User says | Command | Time |
|---|---|---|
| nothing specific, "quick", "check", "test" | `bash run.sh --no-tune` | ~10-20 s |
| "no-tune", "all models quickly" | `bash run.sh --no-tune` | ~2-5 min |
| "full", "final", "with tuning", "real run" | `bash run.sh` | 10-20+ min |
| "leakage", "all features" | `bash run.sh --feature-set all --no-tune` | ~1 min |
| a model name (logistic_regression, random_forest, hist_gradient_boosting) | `bash run.sh --models <name> --no-tune` (add nothing else unless the user asks for tuning) | varies |

Before a **full** run, tell the user it takes 10-20+ minutes and wait for a yes.

## Step 2: run it

Run the command once. Do not run anything else while it runs.

- Success: the output ends with `Pipeline finished. Best model: ...`.
- Failure: stop. Show the last 15 lines of the output and suggest
  `/debug-pipeline`. Do not try to fix it in this skill.

## Step 3: read only the summary

Read `saved_model/reports/summary.txt`. Nothing else, unless the user asks
for more detail (then `saved_model/reports/metrics.csv`).

## Step 4: report in this format

```
Run: <command> (<time taken>)
Selected model: <name>

| Model | Recall | Precision | F2 | PR-AUC |
|---|---|---|---|---|
| ... one row per model from summary.txt ... |

In plain words: <2-3 sentences: how many maintenance cases are caught,
how many alerts are real, why the selected model won>
Note: this run overwrote saved_model/. <If it was not a full run: re-run
`bash run.sh` before submitting.>
```

## How to read the numbers (for the plain-words part)

- Recall: share of machines needing maintenance that were caught.
- Precision: share of alerts that were real.
- Recall of about 0.4-0.55 is the limit of what the sensors show; it is not
  a bug (see AGENTS.md "Domain facts").
- Scores near 1.0 only appear in the leakage run (`--feature-set all`); say
  that this demonstrates leakage, not a better model.
- Models within 0.005 F2 are tied; the tie is broken by PR-AUC.
