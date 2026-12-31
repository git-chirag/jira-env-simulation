---
title: Jira Env Simulation
emoji: 🎫
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
tags:
  - openenv
---

# Jira Env Simulation

Jira Env Simulation is an OpenEnv-compatible environment for evaluating AI agents on a real operational workflow: triaging, assigning, and resolving Jira-style tickets under priority pressure, SLA expectations, and dependency constraints.

New to the repository? Begin with **[START_HERE.md](START_HERE.md)** for the
recommended document order, code-reading path, Colab command map, current versus
legacy files, and continuation steps.

## Current Experiment Status

The environment, data pipeline, QLoRA SFT, GRPO trainer, Hugging Face publishing,
and held-out rollout evaluation are operational. The recommended model is
[RL v5](https://huggingface.co/chirag070901/jirarl-qwen3-0.6b-rl-v5), the first
reinforcement-learning model here to beat its starting model. On 1,000 varied
journeys that nothing had used before, it completed 76.5%, against 69.1% for
SFT-v3 (95% interval of the gain +4.9 to +9.9 points). It is no better than SFT-v3
on the harder suite. See the [RL v5 report](reports/rl_v5/README.md).

| Model | Original episodes | New varied journeys | New harder episodes |
| :--- | ---: | ---: | ---: |
| [SFT-v3](https://huggingface.co/chirag070901/jirarl-qwen3-0.6b-sft-v3) | `60/60` | `691/1000` | `216/280` |
| [RL v5](https://huggingface.co/chirag070901/jirarl-qwen3-0.6b-rl-v5) | `60/60` | `765/1000` | `215/280` |

### Earlier experiments

Neutral-v2 SFT completed all 60 held-out in-distribution episodes with 500/500
productive transitions and zero invalid actions.

The first GRPO experiments showed no improvement. GRPO v1 collapsed to `resolve_ticket` and
reduced mean return from `0.334333` to `0.154`. A redesigned 20-step GRPO-v2
canary exactly matched neutral-v2 SFT, but all 20 candidate groups had zero
reward variance and all 20 optimizer steps had zero gradients, because the
original benchmark was saturated.

The original test split repeats queue states seen in training, so these scores
do not show generalization. An [out-of-distribution suite](reports/ood_v1/README.md)
now exists. In a first sample, neutral-v2 SFT completed 20 of 70 of its episodes.

For the background, read
[the complete handoff](docs/PROJECT_HANDOFF.md),
[the continuation roadmap](docs/TOMORROW_CHECKLIST.md), and
[interview preparation](docs/INTERVIEW_PREP.md) before running another model.
The complete recovery workflow is also available as an executable
[Google Colab notebook](https://colab.research.google.com/github/git-chirag/jira-env-simulation/blob/main/notebooks/recovery_v2_colab.ipynb).

| Policy | Completion | Mean return | Productive transitions | Outcome |
| :--- | ---: | ---: | ---: | :--- |
| SFT v1, neutral evaluation | `0/60` | `0.334333` | `42/660` | Weak workflow policy |
| GRPO v1 | `0/60` | `0.154` | `3/660` | Regressed/collapsed |
| Neutral-v2 SFT | `60/60` | `3.773667` | `500/500` | Former baseline |
| GRPO-v2 canary | `60/60` | `3.773667` | `500/500` | Exact match; zero-gradient no-op |

See the checked-in [GRPO-v1 regression audit](reports/grpo_v1/audit.md) and
[GRPO-v2 saturation audit](reports/grpo_v2/audit.md) for raw behavioral and
training-signal interpretation.

### Scores under the corrected rewards

The returns above were measured before three reward loopholes were fixed.
Rewards used to follow a ticket's current priority, and every step that advanced
no ticket still paid at least `0.01`. On the same 60 held-out episodes, the
expert scored `3.773667`, but escalating tickets first scored about `4.07`,
padding with comments `3.943667`, and padding with failed actions `3.833667`.
None of these beats the expert now.

| Policy | Original return | Corrected return | How it was checked |
| :--- | ---: | ---: | :--- |
| Scripted expert | `3.773667` | `3.773667` | Re-run |
| SFT v1, neutral evaluation | `0.334333` | `0.332167` | Stored trajectories replayed |
| GRPO v1 | `0.154` | `0.154` | Stored trajectories replayed |
| Neutral-v2 SFT | `3.773667` | `3.773667` | Every audited step was productive, so nothing is deducted |
| GRPO-v2 canary | `3.773667` | `3.773667` | Every audited step was productive, so nothing is deducted |
| Random (seed 42) | `0.5865` | `0.459333` | Re-run |

The audit files under `reports/` keep the original numbers. Any other return
measured before these fixes should be re-scored before it is compared.

## Why This Environment Exists

Many production agents look competent on one-shot benchmarks but fail on operational discipline. Real support and incident queues require the agent to:

- identify the most urgent unresolved work
- avoid resolving tickets before ownership is established
- respect blocked dependencies
- resolve important incidents quickly enough to satisfy SLA pressure
- avoid wasting time on administrative churn such as unnecessary reprioritization or repetitive no-op actions

This environment focuses on those behaviors rather than toy-game mechanics.

## OpenEnv Interface

The environment exposes the standard interaction loop:

- `POST /reset` creates an isolated episode and returns its `episode_id`
- `POST /step` applies an action using that `episode_id`
- `GET /state?episode_id=...` reads that episode only

It also exposes:

- `GET /` for a simple API landing response
- `GET /health`
- `GET /docs`
- `WS /ws` for the typed OpenEnv `JiraClient`
- `POST /episodes` to create an episode resource
- `POST /episodes/{episode_id}/steps` to advance it
- `GET /episodes/{episode_id}` to inspect it
- `DELETE /episodes/{episode_id}` to release it

Each episode returns a textual observation, a bounded reward, a `done` flag, and structured state history.
Episodes are independent: interleaved requests from multiple agents cannot
overwrite one another. Inactive episodes expire from the in-memory store after
one hour, and clients may delete them sooner.

## Seeded Scenario Generation

Task definitions act as solvable difficulty templates rather than fixed
episodes. Each reset generates new ticket IDs, titles, ordering, assignees, and
selected backlog priorities. Supplying a seed reproduces the same scenario:

```json
{"task_id": "hard", "seed": 42}
```

Omitting `seed` creates a fresh random seed, returned in the reset response and
shown in the observation. This supports diverse training rollouts while keeping
failures reproducible. Difficulty-critical structure is preserved: urgent work,
dependency relationships, valid ticket references, and a completion path within
the step budget.

## Observation Space

Observations are natural-language Jira summaries. Each observation includes:

- active task name
- current step budget
- ticket summaries for all visible tickets
- assignment status
- blocking dependency status
- priority and workflow state needed to infer the next action

Neutral observations intentionally omit the recommended ticket and next-action
instructions. They are the default for the REST and WebSocket APIs. A guided mode
remains only for reproducing the original hackathon behavior and must not be used
for current training or final evaluation; request it explicitly at reset:

```json
{"task_id": "hard", "seed": 42, "observation_mode": "guided"}
```

In neutral mode, REST step responses also omit the `info` fields that name the
recommended ticket (`focus_ticket_id`, `focus_priority`, and
`selected_recommended_ticket`).

The observation format is intentionally textual so that a general-purpose LLM agent must interpret workflow state rather than rely on a hand-engineered game board.

## Action Space

The action model supports five operational moves:

- `assign_ticket`
- `start_work`
- `resolve_ticket`
- `change_priority`
- `add_comment`

Every action selects a `ticket_id`; action-specific fields provide the assignee,
new priority, justification, or comment when needed. Requests retain the nested
HTTP envelope:

```json
{
  "episode_id": "92bb6ce557c34f339f3a0262729668d5",
  "action": {
    "action": "assign_ticket",
    "ticket_id": 1,
    "assignee": "agent"
  }
}
```

The agent chooses the target and workflow intention. The environment validates
the request against live state and performs the resulting transition.

| Action | Required action fields | Environment effect |
| :--- | :--- | :--- |
| `assign_ticket` | `ticket_id`, `assignee` | Sets ownership without changing status |
| `start_work` | `ticket_id` | Moves an assigned, unblocked ticket from `open` to `in_progress` |
| `resolve_ticket` | `ticket_id` | Moves eligible `in_progress` work to `resolved`; `comment` is optional |
| `change_priority` | `ticket_id`, `priority`, `reason` | Applies a justified triage decision |
| `add_comment` | `ticket_id`, `comment` | Records the agent-supplied note |

Missing action-specific fields, nonexistent tickets, and illegal workflow
transitions return low-reward training feedback rather than silently targeting
a different ticket.

The canonical REST API places the identifier in the URL instead:

```http
POST /episodes/92bb6ce557c34f339f3a0262729668d5/steps
```

with `{"action": {...}}` as the request body. The `/reset`, `/step`, and
`/state` routes remain compatibility aliases for OpenEnv clients.

## Task Ladder

The published benchmark contains three deterministic tasks.

### Easy

An urgent production incident is open, while lower-priority background work is already complete. The agent should focus on the active incident, establish ownership, move it into active work, and close it cleanly.

### Medium

A larger mixed queue is present with several operational tickets already in flight. The agent must still prioritize the urgent incident first, then work through the remaining assigned follow-up tickets efficiently.

### Hard

The queue is crowded and dependency-sensitive. A high-priority blocking incident must be cleared before multiple medium-priority follow-up tickets can be completed, while low-priority backlog remains in view.

## Reward Design

The reward function is dense, bounded, and behavior-aware.

Positive signals:

- assigning the right ticket, especially high-priority work
- resolving tickets cleanly once they are assigned
- clearing dependency blockers in the hard task
- finishing work within SLA windows
- completing an episode without unnecessary detours

Negative signals:

- invalid actions
- trying to resolve blocked or unassigned work
- repeated no-op actions
- unnecessary administrative churn
- low-value comments
- reprioritization that is not justified by SLA risk

### Realism-Oriented Shaping

The current grading logic is designed to reward realistic operational behavior rather than raw endpoint exploitation:

- assignment and resolution are the highest-value actions when they actually advance the queue
- comments are only mildly rewarded when they document risk or blocked work; otherwise they are treated as churn
- priority changes are only useful when a ticket is approaching SLA pressure
- repeated actions that do not move the queue forward are penalized
- all step rewards are clipped into the validator-safe range `0.01` to `0.99`

### SLA Policy

Each ticket carries an implicit SLA window based on its intake priority:

- high priority: 3 steps
- medium priority: 5 steps
- low priority: 7 steps

Resolving within SLA adds a bonus. Missing the window reduces the reward for the resolution step.

### Workflow Prerequisites

The environment intentionally models simple but realistic operational discipline:

- `assign_ticket` gives ownership to the agent but does not automatically start active work
- `start_work` moves an assigned, unblocked ticket from `open` to `in_progress`
- `resolve_ticket` only succeeds when the selected ticket is:
  - assigned
  - already `in_progress`
  - not blocked by dependencies

This means the cleanest `easy` trajectory is now:

1. `assign_ticket`
2. `start_work`
3. `resolve_ticket`

### Exact Grading Rules

All rewards are clipped to the strict OpenEnv-safe range `0.01` to `0.99`.

Rewards use the ticket's **intake priority**, the priority it had at reset.
`change_priority` updates the visible queue and the recommended focus, but it
does not change what a ticket pays, its SLA window, or the ordering penalties.

Base reward maps:

- assignment reward by priority:
  - high: `0.32`
  - medium: `0.26`
  - low: `0.20`
- resolution reward by priority:
  - high: `0.82`
  - medium: `0.66`
  - low: `0.50`

Common action scoring:

- if no valid target ticket exists: `0.01`
- if the action is invalid: `0.01`
- if a blocked ticket is resolved: `0.01`
- `assign_ticket`:
  - successful assignment: reward by priority
  - otherwise: `0.04`
- `start_work`:
  - status updated on an already assigned ticket: `0.22`
  - status updated otherwise: `0.08`
  - no useful change: `0.04`
- `resolve_ticket`:
  - successful resolution:
    - reward by priority
    - `+0.08` if within SLA
    - `-0.15` if beyond SLA
    - `+0.04` if this closes the final remaining ticket
  - failed resolution: `0.02`
- `change_priority`:
  - useful first reprioritization: `0.12` before task-specific bonuses
  - unnecessary reprioritization: `0.02` before penalties
- `add_comment`:
  - useful first documentation on blocked or SLA-risk work: `0.10`
  - low-value comment: `0.02` before penalties

Whatever a step pays without assigning, starting or resolving a ticket is
deducted from the following productive steps (reported as `idle_step_clawback`).
Comments, priority changes, failed actions and invalid model output therefore
cannot raise the return of a completed episode.

Global penalties applied after the action reward:

- repeated action: `-0.05`
- repeated no-progress action: `-0.08`
- no-progress `assign_ticket`, `resolve_ticket`, or `start_work`: `-0.06`
- ignoring a higher-priority ready ticket with a non-assignment action: `-0.07`

Task-specific bonuses:

- `easy`:
  - base bonus: `+0.08`
  - additional `+0.04` for correctly assigning the high-priority focus ticket
  - additional `+0.22` for correctly moving the assigned high-priority ticket into active work
  - additional `+0.04` for resolving the final remaining ticket
- `medium`:
  - `+0.02` when a successful resolution happens and unresolved tickets still remain
- `hard`:
  - `+0.06` when an action clears a dependency
  - `+0.04` for a successful high-priority `assign_ticket` or `resolve_ticket`
  - `-0.08` if a higher-priority ready ticket was available before the action

### Why The Scores Separate By Difficulty

The three published tasks are intentionally different in both queue size and workflow burden:

- `easy` is a short, clean incident workflow with a visible backlog but only one active urgent ticket
- `medium` requires resolving several operational tickets in sequence across a fuller mixed queue
- `hard` combines a larger queue, more medium-priority work, and dependency clearing before follow-up work can be finished

This keeps the benchmark realistic while still deterministic enough for reproducible evaluation.

## Baseline Agent

`inference.py` provides an HTTP inference runner with four explicit policies:

- `raw_llm`: the model acts without correction on neutral observations; use this for honest evaluation
- `safe_llm`: the previous guarded demo behavior with a rule fallback
- `rule`: the deterministic expert used to create demonstrations
- `random`: a lower-bound baseline

Key properties:

- uses the OpenAI client with `API_BASE_URL`, `MODEL_NAME`, and `API_KEY` / `HF_TOKEN`
- emits strict `[START]`, `[STEP]`, and `[END]` logs
- makes the required LLM proxy call on every decision step
- applies a deterministic safety layer on top of the model output
- falls back to a rule-based Jira policy if the model output is unusable

The guarded demo does not blindly trust the model. It accepts model suggestions
only when they fit the visible workflow state. The raw policy intentionally does
not do this: malformed output receives the minimum reward and consumes a
decision, preventing the expert fallback from inflating model results.

## Training Preparation

Training and evaluation code should not send every action through FastAPI.
`rollouts.py` runs isolated `JiraTaskEnvironment` instances directly, while the
HTTP interface remains available for deployment and external agents.

The experiment uses fixed, non-overlapping scenario ranges:

| Split | Scenario seeds | Purpose |
| :--- | :--- | :--- |
| train | `0-999` | demonstrations and policy updates |
| validation | `1000-1199` | model selection |
| test | `2000-2199` | final, untouched reporting |

Generate expert chat-format JSONL files before supervised fine-tuning:

```bash
python prepare_training_data.py --train-episodes-per-task 100 --validation-episodes-per-task 20 --test-episodes-per-task 20 --output-dir data
python validate_training_data.py --data-dir data
```

This creates `train.jsonl`, `validation.jsonl`, `test.jsonl`, and a manifest.
Generated datasets, checkpoints, and experiment outputs are gitignored; publish
the dataset as a versioned Hugging Face Dataset rather than committing it to the
source repository.

After authenticating with `hf auth login`, upload only the validated artifacts:

```bash
python upload_dataset.py --repo-id chirag070901/jira-agent-trajectories
```

Run a held-out baseline evaluation without an API server:

```bash
python evaluate.py --policy rule --split test --episodes-per-task 20
python evaluate.py --policy random --split test --episodes-per-task 20
```

Neutral observations are the default; pass `--observation-mode guided` only to
reproduce the historical hint-bearing baseline.

The reported metrics are completion rate, mean episode return, invalid-action
rate, and mean steps. The same rollout records can later feed SFT and GRPO.

## Phase 2: QLoRA Supervised Fine-Tuning

The current neutral-v2 configuration is `training/sft_neutral_config.json`. It
trains from `chirag070901/jira-agent-trajectories-neutral-v2`, rejects guided
hints, and publishes `chirag070901/jirarl-qwen3-0.6b-sft-neutral-v2`.

The completed run achieved 60/60 neutral held-out episode completions, 500/500
productive transitions, zero invalid actions, and mean return `3.773667`. This
is an in-distribution procedural result, not a production-accuracy claim.

> **Historical v1 workflow:** this section documents the completed guided-data
> experiment for reproducibility. New work must use
> `training/sft_neutral_config.json` and the continuation roadmap linked above.

[Open the Phase 2 notebook in Google Colab](https://colab.research.google.com/github/git-chirag/jira-env-simulation/blob/main/notebooks/phase2_sft_colab.ipynb)

The notebook trains `Qwen/Qwen3-0.6B` on the expert demonstrations using 4-bit
QLoRA. It converts each conversational row into prompt/completion form so only
the expert JSON action contributes to the supervised loss. The reward column is
post-action metadata and is never inserted into the model prompt.

Before running the notebook:

1. select a GPU runtime in Colab
2. add a write-capable `HF_TOKEN` through Colab Secrets
3. enable notebook access for that secret

Training configuration is versioned in `training/sft_config.json`; the reusable
entry point is `training/sft.py`. The notebook uploads checkpoints, final LoRA
adapter weights, validation metrics, and an experiment summary to
`chirag070901/jirarl-qwen3-0.6b-sft`. The untouched test split is reserved for
the environment-level comparison in Phase 3.

## Phase 3: Held-Out SFT Generation Evaluation

[Open the Phase 3 evaluation notebook in Google Colab](https://colab.research.google.com/github/git-chirag/jira-env-simulation/blob/main/notebooks/phase3_sft_evaluation_colab.ipynb)

Token accuracy is not task accuracy. Before reinforcement learning, compare the
base Qwen model and the SFT adapter on all 500 untouched test examples:

```bash
python -m training.evaluate_sft --config training/sft_eval_config.json
```

The evaluator never includes the expert answer in the generation prompt. It
reports strict-JSON rate, action-schema validity, action-name accuracy,
ticket-id accuracy, joint action/ticket accuracy, and exact normalized-action
accuracy. It saves auditable per-example predictions and uploads the results to
`evaluation/sft-held-out` inside the adapter repository. This offline comparison
checks imitation quality; live environment episode return remains the decisive
metric for GRPO.

Run the SFT adapter through 60 complete, held-out environment episodes after
the one-step comparison finishes:

```bash
python -m training.evaluate_sft_rollouts --config training/sft_rollout_config.json
```

This loads the model once and passes each generated action to the same
`JiraTaskEnvironment` used by the API. The checked-in rollout configuration uses
neutral observations containing ticket facts without `Recommended focus` or
next-action instructions. It reports completion rate, mean episode
return, invalid-action rate, mean steps, and per-difficulty results. Full
trajectories are uploaded to `evaluation/sft-environment-rollouts-neutral` in the model
repository so later GRPO results can be compared against the exact baseline.

Previously generated base/SFT outputs can be rescored without a GPU after metric
changes:

```bash
python -m training.rescore_sft_predictions --config training/sft_eval_config.json
```

## Phase 4: Environment-Backed GRPO

Two GRPO experiments are preserved:

- v1 ran 100 steps and regressed into complete `resolve_ticket` collapse.
- v2 ran a bounded 20-step canary from neutral-v2 SFT and exactly matched the
  baseline, but 20/20 reward groups and gradients were zero.

The v2 result is classified as `matched_baseline`: it was safe but added no
measurable benefit. Do not start a longer run until an OOD/failure-state canary
shows regular reward variance, non-zero gradients, and validation improvement.

### GRPO-v3: train on SFT-v3's mistakes

v2 trained only on the expert's own path, where SFT is always right. v3 starts
from SFT-v3, plays varied training journeys with it, and keeps states where its
sampled actions earn different rewards, including states where it is stuck
repeating a rejected action. It refuses to train below 30% of groups with
variation, and stops early if variation disappears or one action takes over.

The first 40-step run did not beat SFT-v3, so SFT-v3 stayed the recommended
model at that point. On 200 varied validation journeys, completion went from 0.705 to 0.660
(95% interval of the difference -0.10 to +0.015). On 60 standard validation
episodes both completed all 60, but mean return fell from 3.770 to 3.729.

Collecting and evaluating also run without a GPU, slowly:

```bash
python -m training.failure_states --journeys 20 --states-path outputs/grpo-v3-states/states.jsonl
python -m training.evaluate_grpo --candidate path/to/adapter --journeys 20 --output outputs/validation.json
```

### Longer RL run from SFT-v3

GRPO-v3 learned from 80 groups of sampled actions, drawn once from the starting
model, and that did not carry over to new journeys. `training/rl.py` runs 300
updates of 32 groups with 8 actions each. Its journeys follow the model as it
changes, so it practises on its current mistakes. The checkpoint that completes
the most varied validation journeys is kept, provided the standard validation
episodes stay as good as SFT-v3's. Settings are in `training/rl_config.json`.

`training/evaluate_final.py` then compares that checkpoint with SFT-v3 on
episodes nothing has used before: 1,000 varied journeys, which decide the result,
and 280 from the harder suite. The original 60 test episodes are run unchanged
beside them. With 1,000 paired journeys, a gain of about 4 points in completion
is detected 80% of the time. Run it once.

On a free Colab T4, from a Mac or Linux terminal:

```bash
uv tool install google-colab-cli
stage() { (echo "import sys; sys.argv = ['colab_rl.py', '$1']"; cat training/colab_rl.py) | colab exec -s jira-rl --timeout 0; }
save() { colab download -s jira-rl /content/rl-results.zip rl-results.zip; }

colab new --gpu T4 -s jira-rl
(while sleep 300; do save; done) & saver=$!
stage train; save
kill $saver
colab stop -s jira-rl
```

Run `stage final` the same way if training says it kept a checkpoint. A free
session can end early. To continue, create a new session, upload the last saved
file, and run the same stage again:

```bash
colab new --gpu T4 -s jira-rl
colab upload -s jira-rl rl-results.zip /content/rl-results.zip
```

Kaggle also gives free T4 GPUs: 12 hours per session and about 30 hours a week.
There the same run and final test go unattended in a private notebook, so the
computer that started them can sleep. Each session stops itself after 11 hours.

```bash
python3 training/prepare_kaggle.py USERNAME --session 1    # push the commit first
kaggle kernels push -p outputs/kaggle/jirarl-rl-v5-1 --accelerator NvidiaTeslaT4 -t 42600
kaggle kernels status USERNAME/jirarl-rl-v5-1
kaggle kernels logs USERNAME/jirarl-rl-v5-1 -f                  # live progress
kaggle kernels output USERNAME/jirarl-rl-v5-1 -p rl-results     # once it has ended
```

The log ends with an `OUTCOME` line. If it says unfinished, wait until the
status is complete and repeat with `--session 2`, which continues from session 1.

`training/rl_config.json` is the first long run, which learned from 8 sampled
actions per state. Varied validation completion rose from 70.0% to 77.5% (update
225) and 77.0% (update 300), but no checkpoint was kept, because the return on
the 60 standard episodes fell from 3.770 to 3.683 and 3.710. The final test did
not run. By update 300 the policy skipped some hard-task tickets whose blocker
was already resolved. The signal also thinned out: where SFT-v3 is wrong, it
typically gives the right action about 1% probability, so samples rarely
contain it.

`training/rl_v5_config.json`, used by the commands above, is the second long run.
It beat SFT-v3 on the final test: see the [report](reports/rl_v5/README.md). The
final test episodes are now used, so another run needs new ones. It differs in
three ways:

- It scores every possible move and raises the probability of the right ones.
- Hard standard episodes are 15% of its training journeys instead of 5%.
- A checkpoint must complete every standard episode SFT-v3 does, without clear
  mistakes in more than 3 of the 60. Return is reported but does not decide. It
  depends on a time limit the prompt never shows, and the order of
  equal-priority tickets alone moves it between 3.71 and 3.89.

> **Historical v1 workflow:** the following commands reproduce the archived
> experiment that regressed. Do not continue training this adapter. The v2
> canary is also complete; `docs/TOMORROW_CHECKLIST.md` describes the next OOD
> evaluation phase rather than another long run.

[Open the Phase 4 GRPO notebook in Google Colab](https://colab.research.google.com/github/git-chirag/jira-env-simulation/blob/main/notebooks/phase4_grpo_colab.ipynb)

GRPO begins from `chirag070901/jirarl-qwen3-0.6b-sft` and trains the existing
LoRA adapter in 4-bit mode. Each neutral Jira state produces four sampled JSON
actions. The custom reward function reconstructs that exact seeded state,
executes the candidate through `JiraTaskEnvironment`, and returns its shaped
environment reward. A small secondary reward preserves the executable schema.

Always run the five-step local smoke test first:

```bash
python -m training.grpo --config training/grpo_config.json --max-steps 5 --output-dir /content/jirarl-grpo-smoke --no-push
```

The archived 100-step checkpointed experiment was run as follows:

```bash
python -m training.grpo --config training/grpo_config.json
```

Do not rerun this command as a recovery attempt; it preserves the known v1
reward design only for reproducibility.

The five-step Colab smoke test has been completed successfully: it loaded all
500 neutral prompt states, sampled four actions per prompt, ran five optimizer
steps in 27.3 seconds, and saved the local adapter. A reported smoke-test loss
of `0.0` is not by itself a quality result because GRPO centers advantages
within each sampled group. Reward trends and held-out environment rollouts are
the decisive measures.

See [Training Troubleshooting, Results, and Follow-up Work](docs/TRAINING_TROUBLESHOOTING.md)
for the SFT/GRPO errors encountered in Colab, their root causes and fixes, and
the prioritized work required after the full run.

The Hub strategy keeps a resumable `last-checkpoint` in
`chirag070901/jirarl-qwen3-0.6b-grpo`. After a Colab interruption, authenticate
in a new GPU runtime and run:

```bash
python -m training.grpo --config training/grpo_config.json --resume-from-hub
```

After the final adapter has uploaded, evaluate it on the same 60 untouched
neutral episodes used for the SFT baseline:

```bash
python -u -m training.evaluate_sft_rollouts --config training/grpo_rollout_config.json
```

The summary and raw trajectories are uploaded to
`evaluation/grpo-environment-rollouts-neutral` in the GRPO model repository.
Compare that summary directly with the SFT neutral baseline; no retraining or
paid inference service is required for the comparison.

### Deterministic Safe-Policy Scores

The current deterministic safe policy achieves the following local scores over the published tasks:

| Task | Latest Local Baseline |
| :--- | ---: |
| `easy` | `0.650` |
| `medium` | `0.481` |
| `hard` | `0.373` |

These are trajectory means over fixed reference seeds (`101`, `202`, and `303`)
and provide a stable local reference point for debugging and regression checks.

These scores come from the rule policy, not from `raw_llm`, and are identical in
neutral and guided mode.

> **Earlier `raw_llm` and `safe_llm` runs are not comparable.** Until the API
> defaulted to neutral, `inference.py` always received guided observations that
> named the recommended ticket and next move. Any hosted-model score recorded
> with it before that change was hint-assisted and should be rerun. No such score
> is published in this README; the SFT and GRPO results above were collected
> in-process with neutral observations and are unaffected.

## Failure Modes

Weak agents in this environment usually fail in a few predictable ways:

- they try to resolve work before ownership is established
- they skip the `start_work` transition and attempt to close tickets that are not yet actively in progress
- they spend steps on comments or reprioritization when the queue needs operational work instead
- they ignore dependency blockers and attempt follow-up work too early
- they waste steps on low-priority items while higher-priority ready work is still available

## Strong Agent Behavior

Stronger agents are distinguished by disciplined workflow sequencing:

- they identify the highest-priority ready ticket first
- they assign the focus ticket before attempting execution
- they move assigned work into `in_progress` before resolving it
- they clear blockers before working dependent tickets
- they minimize administrative churn and keep the queue moving forward

## Example Trajectory

For the `hard` task, a strong short trajectory is:

1. `assign_ticket` on the high-priority blocking incident
2. `start_work` on the blocker
3. `resolve_ticket` on the blocker
4. continue activating and resolving the newly unblocked follow-up tickets in priority order

This sequence clears the dependency chain without wasting steps and yields a strong score.

## Running Locally

### Docker

```bash
docker build -t jira-env .
docker run -p 7860:7860 jira-env
```

### Direct Python

```powershell
python server.py
```

### Baseline Inference

Windows PowerShell:

```powershell
$env:API_BASE_URL="https://router.huggingface.co/v1"
$env:MODEL_NAME="gpt-4o-mini"
$env:HF_TOKEN="your_token_here"
$env:ENV_BASE_URL="http://127.0.0.1:7860"
python inference.py --policy raw_llm
```

POSIX shell:

```bash
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=gpt-4o-mini
export HF_TOKEN=your_token_here
export ENV_BASE_URL=http://127.0.0.1:7860
python inference.py --policy raw_llm
```

## Validation and Development Notes

- `openenv.yaml` declares the benchmark metadata and task list
- `tasks/definitions.py` defines the published task scenarios
- `tasks/scenarios.py` generates seeded, constrained scenario variations
- `tasks/graders.py` contains the reward shaping logic
- `server/jira_environment.py` contains the stateful Jira workflow simulation
- `server/episode_store.py` owns isolated in-memory episode resources
- `server/app.py` exposes the HTTP app used by Docker and Hugging Face Spaces

`server/jira_environment.py` is the single authoritative transition engine.
Both REST episodes and WebSocket client sessions create isolated instances of
that same class.

To run a local validation pass:

```bash
openenv validate
```

<!-- noop: trigger rebuild -->
