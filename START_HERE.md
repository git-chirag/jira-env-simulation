# Start Here: Understanding JiraRL

This is the recommended entry point for understanding, demonstrating, or later
continuing the project. It separates the current neutral-v2 work from historical
experiments and maps every Colab command to the source file that executed it.

## Choose your path

### I have 15 minutes

Read these in order:

1. This file
2. `README.md` — product purpose, API, environment, and headline results
3. `docs/PROJECT_HANDOFF.md` — full experiment history and technical decisions
4. `docs/INTERVIEW_PREP.md` — how to explain the project accurately

### I want to understand the code

Follow the code-reading order below. Do not begin with the training scripts;
first understand what one environment action means and how state changes.

### I want to continue the research

Read `docs/TOMORROW_CHECKLIST.md`. The next step is learning
from the failures in `reports/ood_v1/README.md`, not a longer GRPO run.

## Architecture at a glance

### Online/API interaction

```mermaid
sequenceDiagram
    participant A as Agent/client
    participant API as FastAPI routes
    participant S as EpisodeStore
    participant E as JiraTaskEnvironment
    participant G as Scenario + grader

    A->>API: POST /reset
    API->>S: create isolated episode
    S->>E: reset(task, seed, neutral/guided)
    E->>G: build seeded ticket scenario
    E-->>A: episode_id + observation
    A->>API: POST /step with structured action
    API->>S: locate episode
    S->>E: step(action)
    E->>G: validate transition and grade effect
    E-->>A: next observation + reward + done + metadata
```

### Training and evaluation

```mermaid
flowchart LR
    Expert["Rule expert"] --> Generator["prepare_training_data.py"]
    Generator --> Validator["validate_training_data.py"]
    Validator --> HFData["Hugging Face dataset"]
    HFData --> SFT["training/sft.py"]
    SFT --> SFTRollout["evaluate_sft_rollouts.py"]
    SFTRollout --> SFTGate["check_rollout_gate.py"]
    SFT --> GRPO["training/grpo.py"]
    GRPO --> GRPORollout["same rollout evaluator"]
    SFTRollout --> Compare["check_improvement_gate.py"]
    GRPORollout --> Compare
    Compare --> Audit["analyze_rollouts.py"]
```

FastAPI is the external interface. Data generation, training rewards, and model
evaluation call the same `JiraTaskEnvironment` directly in-process to avoid HTTP
overhead while preserving identical behavior.

## Recommended code-reading order

### 1. Public data contract — `models.py`

Start with `JiraTaskAction`, `JiraTaskObservation`, and `JiraTaskState`.

Understand:

- which actions the model may choose
- why every action includes a `ticket_id`
- which extra fields assignment, priority, and comments require
- the nested API request envelope

### 2. Task templates — `tasks/definitions.py`

This defines the easy, medium, and hard workflow shapes and their action
budgets. It explains why completed episodes use 3, 8, and 14 actions.

### 3. Seeded scenario generation — `tasks/scenarios.py`

Read `build_task_scenario`. It turns a task template and seed into reproducible
ticket IDs, titles, priorities, ordering, assignees, and dependencies.

### 4. Authoritative state machine — `server/jira_environment.py`

This is the most important code file. Read the `Ticket` model and then
`JiraTaskEnvironment.reset` and `JiraTaskEnvironment.step`.

Trace what happens for:

1. `assign_ticket`
2. `start_work`
3. `resolve_ticket`
4. an invalid or blocked transition

The environment, not the agent, owns status changes and legality.

### 5. Reward logic — `tasks/graders.py`

Read `grade_action` and `_grade_common`. Rewards depend on the transition that
actually occurred, not merely the action name the model requested.

### 6. Policies and action parsing — `policies.py`

Read in this order:

1. `normalize_action`
2. `_neutral_ticket_states`
3. `_neutral_rule_action`
4. `RuleBasedPolicy`
5. `RandomPolicy`
6. `HostedLLMPolicy` and `GuardedLLMPolicy`

The rule policy is the expert used for data generation. Hosted LLM policies are
optional demonstrations and were not required for QLoRA or GRPO training.

### 7. One complete episode — `rollouts.py`

Read `collect_episode`. It creates a fresh environment, repeatedly asks a policy
for an action, executes it, and stores `StepRecord` objects. This is the bridge
between policies, datasets, evaluation, and RL.

### 8. Episode isolation — `server/episode_store.py`

This maps each `episode_id` to its own environment instance and prevents
concurrent agents from overwriting shared state.

### 9. API layer — `server/app.py`

Focus on `_create_episode`, `_step_episode`, `_get_episode_state`, and the route
functions near the bottom. `server.py` is only a compatibility entry point.

### 10. Agent demonstration — `inference.py`

This demonstrates rule, random, hosted-LLM, and guarded-LLM policies interacting
with the running API. It is not the QLoRA training loop. A hosted policy may
require an external API key; the completed training experiments did not.

### 11. Dataset pipeline

Read:

1. `experiment_splits.py` — disjoint seed ranges
2. `prepare_training_data.py` — neutral expert trajectory generation
3. `validate_training_data.py` — schema, duplicates, split, and hint checks
4. `upload_dataset.py` — revalidation and Hugging Face upload
5. `dataset_card.md` — published dataset meaning and limitations

The v1 leak was caused by guided observations containing `Recommended focus`
and explicit next-action language. Neutral-v2 generation omits those clues, and
both validation and SFT reject them.

### 12. SFT pipeline

Read:

1. `training/sft_neutral_config.json` — exact successful run settings
2. `training/sft.py` — QLoRA loading, prompt/completion conversion, training,
   evaluation, checkpointing, and upload
3. `training/sft_neutral_rollout_config.json` — held-out episode settings
4. `training/evaluate_sft_rollouts.py` — model policy and complete evaluation
5. `training/check_rollout_gate.py` — minimum quality and anti-collapse checks

The neutral-v2 adapter completed 60/60 held-out in-distribution
episodes and made 500/500 productive transitions.

### 13. GRPO pipeline

Read:

1. `training/grpo_v2_canary_config.json` — bounded 20-step v2 settings
2. `training/grpo.py` in this order:
   - `build_prompt_rows`
   - `reconstruct_environment`
   - `jira_environment_reward`
   - `balanced_progress_reward`
   - `run_training`
3. `training/grpo_v2_rollout_config.json`
4. `training/check_improvement_gate.py`
5. `training/analyze_rollouts.py`

GRPO v1 regressed. GRPO v2 exactly matched SFT but had 20/20 zero-variance
groups and 20/20 zero-gradient steps. It is a useful no-op canary, not an
improved model.

### 14. Tests

After reading each subsystem, use its test as an executable example:

- `tests/test_structured_actions.py` — action and transition rules
- `tests/test_episode_isolation.py` — concurrent state isolation
- `tests/test_scenario_generation.py` — deterministic solvable scenarios
- `tests/test_training_pipeline.py` — expert rollouts and data format
- `tests/test_sft_setup.py` — SFT prompt safety
- `tests/test_sft_rollout_setup.py` — neutral evaluation
- `tests/test_grpo_setup.py` — GRPO prompts, rewards, and compatibility
- `tests/test_rollout_analysis.py` — collapse and zero-gradient analysis
- `tests/test_rollout_gate.py` and `test_improvement_gate.py` — promotion rules

Run everything with:

```bash
python -m unittest discover -s tests -v
```

## What was run in Google Colab?

Yes—the commands are stored in the repository.

### Definitive neutral-v2 reproduction

`notebooks/recovery_v2_colab.ipynb` contains the complete executable sequence
used for the final experiment:

| Colab stage | Command implementation | Configuration/output |
| :--- | :--- | :--- |
| Authenticate, clone, install | Notebook setup cells | `requirements-training.txt`, `requirements.txt` |
| Generate neutral data | `prepare_training_data.py` | `/content/jira-data-neutral-v2` |
| Validate leakage/splits | `validate_training_data.py` | `statistics.json` |
| Upload data | `upload_dataset.py` | `jira-agent-trajectories-neutral-v2` |
| Train QLoRA SFT | `training/sft.py` | `training/sft_neutral_config.json` |
| Evaluate SFT episodes | `training/evaluate_sft_rollouts.py` | `training/sft_neutral_rollout_config.json` |
| Gate SFT | `training/check_rollout_gate.py` | SFT rollout JSONL |
| Train 20-step GRPO canary | `training/grpo.py` | `training/grpo_v2_canary_config.json` |
| Evaluate GRPO episodes | `training/evaluate_sft_rollouts.py` | `training/grpo_v2_rollout_config.json` |
| Compare SFT and GRPO | `training/check_improvement_gate.py` | both rollout JSONL files |
| Produce final audit | `training/analyze_rollouts.py` | `/content/grpo-v2-audit` |

The notebook is now historical reproduction. Do not rerun its long operations
unless you intentionally want to reproduce the published artifacts.

### Historical notebooks

- `notebooks/phase2_sft_colab.ipynb` — guided SFT-v1 workflow and Colab fixes
- `notebooks/phase3_sft_evaluation_colab.ipynb` — one-step SFT evaluation
- `notebooks/phase4_grpo_colab.ipynb` — GRPO-v1 smoke/full/resume workflow

Use them to understand experiment history, not as the next recommended run.
The errors and fixes encountered in those notebooks are documented in
`docs/TRAINING_TROUBLESHOOTING.md`.

## Where are the results?

### In this repository

- `reports/grpo_v1/audit.md` — GRPO-v1 collapse
- `reports/grpo_v2/audit.md` — GRPO-v2 exact-match/zero-gradient saturation
- `reports/rl_v5/README.md` — RL v5, the current recommended model, against SFT-v3
- `docs/PROJECT_HANDOFF.md` — all experiment metrics and interpretation

### On Hugging Face

- `chirag070901/jira-agent-trajectories-neutral-v2` — current data
- `chirag070901/jirarl-qwen3-0.6b-rl-v5` — recommended adapter (RL v5)
- `chirag070901/jirarl-qwen3-0.6b-sft-v3` — SFT-v3, the model RL v5 started from
- `chirag070901/jirarl-qwen3-0.6b-sft-neutral-v2` — earlier adapter and SFT rollouts
- `chirag070901/jirarl-qwen3-0.6b-grpo-v2-canary` — canary and GRPO rollouts/audit

Historical v1 repositories remain preserved for comparison.

## Current versus legacy files

| Current | Legacy/reproduction |
| :--- | :--- |
| `training/sft_neutral_config.json` | `training/sft_config.json` |
| `training/sft_neutral_rollout_config.json` | `training/sft_rollout_config.json` |
| `training/grpo_v2_canary_config.json` | `training/grpo_config.json` |
| `training/grpo_v2_rollout_config.json` | `training/grpo_rollout_config.json` |
| `notebooks/recovery_v2_colab.ipynb` | phase 2/3/4 notebooks |
| `reports/grpo_v2/` | `reports/grpo_v1/` |

Legacy files are retained because they make the failed experiment reproducible
and support the interview explanation. Do not delete them merely because they
are not the recommended path.

## A practical learning session

Use this order when returning to the code after a break:

1. Run `tests/test_structured_actions.py`.
2. Read `models.py` and trace one action through `JiraTaskEnvironment.step`.
3. Run `python evaluate.py --policy rule --split test --episodes-per-task 1 --observation-mode neutral`.
4. Read the resulting `StepRecord` flow in `rollouts.py`.
5. Trace one generated row from `prepare_training_data.py` into `training/sft.py`.
6. Trace one GRPO completion through `reconstruct_environment` and
   `balanced_progress_reward`.
7. Compare `reports/grpo_v1/audit.md` and `reports/grpo_v2/audit.md`.
8. Read the continuation plan and run the OOD evaluation only after the above
   flow is clear.

## What to work on next

Do not start another long run. Read
the first results in `reports/ood_v1/README.md`, then
collect seed-disjoint recovery examples only for real failure modes. A new GRPO
canary is justified only if candidates receive different rewards and gradients
are regularly non-zero.
