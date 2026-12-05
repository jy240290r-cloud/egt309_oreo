# Coding helper agent (Hermes Agent)

This repo is set up for **[Hermes Agent](https://hermes-agent.nousresearch.com/docs)**
(open source, MIT, by Nous Research) as a coding and debugging helper. The agent
runs in your terminal, reads the project, runs the pipeline, finds the cause of
errors and proposes or applies fixes, asking before risky commands.

The agent itself is small (a Python CLI on your PC). The **model** is separate
and configurable: a hosted model by default, or a local model with Ollama.

## What is in this repo for the agent

| File | Purpose |
|---|---|
| `AGENTS.md` | Project context Hermes loads automatically: layout, run commands, rules (no leakage, settings in config, explain before editing), known pitfalls |
| `.hermes/skills/debug-pipeline/SKILL.md` | `/debug-pipeline`: reproduce with a fast run, find the root cause, minimal fix, re-run to prove it |
| `.hermes/skills/add-model/SKILL.md` | `/add-model`: add a new model class following the `BaseModel` pattern, then test it |
| `agent/hermes-config.example.yaml` | Reference settings: hosted vs local model, approval mode, optional Docker sandbox |
| `agent/ollama/Modelfile` | Builds the local model with the 64K context Hermes needs |

## 1. Install Hermes (once per computer)

**Windows (PowerShell, no admin needed):**
```powershell
iex (irm https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.ps1)
```
Then open a **new** terminal. Hermes needs Git for Windows with Git Bash, which
you already have for this project.

**Linux / macOS / WSL2:**
```bash
curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash
```

Check it works: `hermes --version`

## 2. Choose the model

### Option A (default): hosted model, any laptop

1. Create an API key at <https://openrouter.ai/keys>.
2. Run `hermes setup`, choose **OpenRouter**, paste the key. The key is stored
   in Hermes' own `.env` outside this repo. Never commit a key.
3. Run `hermes model`, choose **Enter custom model name** if it is not listed,
   and enter `nvidia/nemotron-3-ultra-550b-a55b:free` (free, rate-limited).
   If you are asked for a reasoning effort, `medium` is a good default.
   **Do not accept the picker's default model:** it is one of the most
   expensive. Free models on OpenRouter come and go; if the free model is
   removed, pick another `:free` model or a cheap paid one (needs credit).

Free OpenRouter models require accepting their data policy in your OpenRouter
privacy settings; your prompts and code are sent to the provider.

### Option B: local model with Ollama, offline and free

Practical only with **16 GB RAM or more**; on a laptop without a GPU, replies
are slow, and an 8B model debugs noticeably worse than option A.

1. Install Ollama from <https://ollama.com>.
2. Build the model from the project root:
   ```bash
   ollama pull qwen3:8b
   ollama create egt309-coder -f agent/ollama/Modelfile
   ```
3. Run `hermes setup`, choose **Custom Endpoint**, base URL
   `http://localhost:11434/v1`, no API key, model `egt309-coder`.
   (Or copy option B from `agent/hermes-config.example.yaml`.)
4. If replies time out, add `HERMES_API_TIMEOUT=1800` to Hermes' `.env`.

**Switching** during a chat: `/model egt309-coder --provider ollama` or
`/model nvidia/nemotron-3-ultra-550b-a55b:free --provider openrouter` (add `--global` to keep it).

## 3. Safety settings (recommended)

Make Hermes ask before every risky command (including `pip install`):
```
hermes config set approvals.mode manual
hermes config get approvals          # check it shows mode: manual
```
The default (`smart`) lets the agent decide some commands are safe on its own. `AGENTS.md` also tells it to explain and wait before
editing any file.

**Optional sandbox:** to run the agent's commands inside the project's Docker
image instead of on your PC, build it with `docker compose build`, then enable
the `terminal:` block in the example config.

## 4. Enable the project skills (once per clone)

From the project root:
```bash
hermes skills trust
```
Hermes only loads skills from a repo you have trusted.

## 5. Use it

Start Hermes **from the project root** so it reads `AGENTS.md`:
```bash
cd egt309_oreo
hermes
```

Example requests:
```
/debug-pipeline run.sh fails with "ModuleNotFoundError: No module named 'yaml'"
/debug-pipeline the leakage demo scores 1.0 - is that a bug?
/add-model add an ExtraTreesClassifier and compare it with random forest
explain what tune_threshold in src/trainer.py does, step by step
why does random forest get selected over logistic regression in the last run?
```

A good debugging answer from the agent ends with: the cause, the fix (file and
function), and the command it ran to prove the fix with its output.

## Model choice: why these defaults

- **The agent needs tool calling and a long context.** It reads files and runs
  commands through tool calls, and Hermes needs at least a 64K-token context.
  Models without tool calling can only chat.
- **Hosted `nemotron-3-ultra-550b-a55b:free`** is a large model with tool
  calling and a long context, so it can read every file and traceback it needs,
  at no cost. It replaced `qwen/qwen3-coder:free`, which OpenRouter removed
  (requests now fail with "This model is unavailable for free"). The agent
  install stays small because the model runs on the provider's servers.
- **Local `qwen3:8b`** is about the largest tool-calling model a typical laptop
  can hold with a 64K context. It is fine for explaining code and simple fixes,
  but less reliable at multi-step debugging. With a 16-24 GB GPU, change the
  Modelfile to `gpt-oss:20b` or `qwen3-coder:30b`.
