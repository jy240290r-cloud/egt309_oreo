---
name: debug-pipeline
description: Reproduce, diagnose and fix an error or wrong result in the EGT309 maintenance pipeline, then prove the fix with a fast run.
version: 1.0.0
author: Group Oreo
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [debugging, python, scikit-learn, pipeline, egt309]
    related_skills: [systematic-debugging]
---

# Debug the EGT309 pipeline

## When to use

The user reports an error, a traceback, a failing `run.sh`, or results that
look wrong (for example scores near 1.0, or a model never selected).

## Procedure

1. **Reproduce with the fastest command that shows the problem.** Start with
   `bash run.sh --models logistic_regression --no-tune` (~10-20 s). Always go
   through `run.sh`: it picks the Python that has the project's packages
   (see AGENTS.md "Which Python to use"). Never `pip install` without asking.
   Only widen it (`--models random_forest`, all models, tuning) if the problem
   needs it. Never start `bash run.sh` with tuning just to reproduce a bug.
2. **Read the whole traceback, bottom-up.** Note the exception type and the
   deepest frame inside `src/`. Open that file around that line. Do not guess
   from the message alone.
3. **Check `AGENTS.md` "Known pitfalls" first.** Most failures in this repo are
   one of those (config `__init__.py`, CRLF, wrong Python, stub methods, leakage).
4. **State the root cause in one sentence** and the evidence for it, before
   proposing any change. If you are not sure, add a temporary `logger.debug` or
   run a one-line `python -c` check to confirm, then remove it.
5. **Propose the smallest fix** (file, function, what changes and why). Wait for
   the user to agree, unless they already asked you to apply fixes.
6. **Apply the fix** following the repo rules: settings in `config.yaml`,
   docstrings kept up to date, no hard-coded values, no leaky columns.
7. **Verify.** Syntax-check changed files with the Python `run.sh` printed
   (`<that python> -m py_compile <file>`), then the same fast command from step 1. Show the last lines of the output, including
   `Pipeline finished. Best model: ...`.
8. **Report** in three short parts: cause, fix (file and function), proof (the
   command and its result). Suggest a commit message in the imperative mood.

## Pitfalls

- Wrong-looking metrics are not always bugs. Recall around 0.4 to 0.55 is the
  data's limit (see AGENTS.md "Domain facts"); do not "fix" it by adding leaky
  columns or tuning on the test set.
- `saved_model/` is generated output; fix the code, then re-run, never edit it.
  Every test run overwrites it, so remind the user to re-run the full pipeline
  before submitting.
- `ModuleNotFoundError` after running `python` directly is the agent's own
  Python, not a project bug: re-run through `bash run.sh`.
- If the bug is in a teammate's file (see README ownership table), explain it
  and let the user decide who changes it.

## Verification

The fix is done only when the reproducing command from step 1 finishes with
`Pipeline finished` and no new warnings appear compared with before.
