# JiraRL Project Handoff

## Executive status

The project successfully delivers a stateful Jira-style reinforcement-learning
environment, expert data generation, QLoRA SFT, environment-backed GRPO,
checkpointing, Hugging Face publishing, and held-out episode evaluation.

The current learned policy is **not yet successful**. SFT learned valid JSON but
collapsed mostly to `assign_ticket`. GRPO v1 shifted that collapse to
`resolve_ticket` and reduced held-out return. The infrastructure is useful and
auditable; the policy-quality claim must remain negative until a recovery run
passes the checked-in gates.

## System architecture

```mermaid
flowchart LR
    Agent["LLM policy"] -->|"structured action"| Env["JiraTaskEnvironment"]
    Env -->|"observation + reward"| Agent
    Env --> Store["episode state"]
    Env --> Grader["transition grader"]
    Expert["rule expert"] --> Data["Hugging Face trajectories"]
    Data --> SFT["QLoRA SFT adapter"]
    SFT --> GRPO["GRPO candidate sampling"]
    GRPO --> Env
    SFT --> Eval["neutral held-out rollouts"]
    GRPO --> Eval
```

### Runtime components

- `server/jira_environment.py` owns ticket state, legal transitions, episode
  termination, neutral/guided observations, and transition metadata.
- `tasks/definitions.py` defines easy, medium, and hard workflow templates.
- `tasks/scenarios.py` produces reproducible IDs, titles, priorities, ordering,
  assignees, and dependency graphs from a seed.
- `tasks/graders.py` converts transition facts into dense bounded rewards.
- `server/episode_store.py` isolates concurrent API episodes.
- `server/app.py` exposes OpenEnv-compatible and REST-style endpoints.
- `models.py` defines the public action, request, observation, and state schemas.

### Training components

- `prepare_training_data.py` collects deterministic expert trajectories.
- `validate_training_data.py` verifies schemas, split isolation, duplicates,
  visible ticket IDs, reward bounds, and now guided-hint leakage.
- `training/sft.py` trains the QLoRA cold-start adapter.
- `training/evaluate_sft.py` performs one-step generation diagnostics.
- `training/evaluate_sft_rollouts.py` performs complete neutral episodes.
- `training/grpo.py` samples candidate actions and scores them in the real state
  machine.
- `training/analyze_rollouts.py` audits behavioral collapse and GRPO signal.
- `training/check_rollout_gate.py` and `training/check_improvement_gate.py`
  prevent weak policies from being promoted to longer runs.

## What was built, in order

1. The original hackathon environment was cleaned into a typed action/state
   contract and an authoritative state machine.
2. Episode IDs and an episode store were added so concurrent agents do not
   overwrite global state.
3. Scenario generation was seeded and split into non-overlapping train,
   validation, and test ranges.
4. The action space was expanded from choosing only an action name to choosing
   the action, ticket, and action-specific arguments.
5. A deterministic expert generated 2,500 train, 500 validation, and 500 test
   action examples.
6. Qwen3-0.6B received a 4-bit QLoRA SFT adapter and was published to Hugging
   Face.
7. A one-step held-out evaluator, raw prediction artifacts, complete episode
   evaluator, and neutral observation mode were added.
8. A GRPO trainer sampled four actions per state and used the live environment
   reward without a paid model API.
9. Colab compatibility, checkpoint uploading, resume-from-Hub, and public model
   artifacts were completed.
10. The negative GRPO result was audited from raw trajectories and trainer logs,
    and a neutral-v2 recovery workflow was prepared.

## Verified artifacts

| Artifact | Repository |
| :--- | :--- |
| Guided v1 dataset | `chirag070901/jira-agent-trajectories` |
| SFT v1 adapter | `chirag070901/jirarl-qwen3-0.6b-sft` |
| GRPO v1 adapter | `chirag070901/jirarl-qwen3-0.6b-grpo` |
| Neutral-v2 dataset (to create) | `chirag070901/jira-agent-trajectories-neutral-v2` |
| Neutral-v2 SFT (to create) | `chirag070901/jirarl-qwen3-0.6b-sft-neutral-v2` |
| GRPO-v2 canary (conditional) | `chirag070901/jirarl-qwen3-0.6b-grpo-v2-canary` |

The complete v1 behavioral audit is checked in at
`reports/grpo_v1/audit.json` and `reports/grpo_v1/audit.md`.

## Experiment results

### SFT training

- Train examples: 2,500
- Validation examples: 500
- Reserved test examples: 500
- Train loss: approximately `0.3469`
- Validation loss: approximately `0.2516`
- Mean token accuracy: approximately `0.9217`

Token accuracy is not task completion. It measures next-token agreement with an
expert completion under teacher-forced evaluation.

### One-step SFT evaluation

SFT reported 100% normalized action match on 500 held-out rows. This was not
literal train/test row leakage: seed ranges and exact content hashes were
disjoint. It was nevertheless an invalid quality proxy because all 2,500 train
prompts contained `Recommended focus` plus an explicit next-move sentence, and
the test prompts used the same guided template. The model learned an easy,
highly templated mapping.

The base model's original 0% schema-valid result was also explained: it emitted
strict JSON, but used string ticket IDs and frequently omitted required
action-specific fields. Rescoring showed 28% semantic action accuracy and 99.4%
semantic ticket visibility, not zero understanding.

### Honest neutral rollout baseline

| Metric | SFT v1 |
| :--- | ---: |
| Completion rate | `0.0` |
| Mean episode return | `0.334333` |
| Invalid-action rate | `0.0` |
| Mean steps | `11.0` |

Raw behavior:

- `assign_ticket`: 477/660 actions
- `resolve_ticket`: 183/660 actions
- Productive transitions: 42/660 (`6.36%`)
- Same-action repetition rate: `95.33%`
- No `start_work` action was emitted during these rollouts

SFT learned formatting and target selection better than workflow sequencing.

### GRPO v1

- Prompt states: 500
- Candidate generations: 4 per group
- Optimizer steps: 100
- Runtime: 513 seconds
- Train loss: `0.000441`

| Metric | SFT v1 | GRPO v1 | Change |
| :--- | ---: | ---: | ---: |
| Completion rate | `0.0` | `0.0` | `0.0` |
| Mean episode return | `0.334333` | `0.154` | `-0.180333` |
| Productive transition rate | `0.063636` | `0.004545` | `-0.059091` |
| Dominant action rate | `0.722727` | `1.0` | `+0.277273` |

GRPO emitted `resolve_ticket` on all 660 evaluation steps:

- 594 failed because the ticket was unassigned
- 56 failed because the ticket had not entered `in_progress`
- 7 failed because a dependency blocked resolution
- 3 actually resolved a ticket

## Root-cause analysis

### 1. SFT target leakage through guided observations

Every v1 training row included a recommended ticket and a sentence describing
the next workflow stage. The test set was seed-disjoint but template-identical.
This explains the perfect one-step metric and the sharp failure when hints were
removed.

### 2. The SFT policy already had action collapse

Neutral SFT rollouts repeatedly assigned or attempted to resolve tickets and
never emitted `start_work`. GRPO therefore began from a schema-valid but
strategically weak policy, not a capable workflow policy.

### 3. GRPO received no learning signal on most steps

Trainer logs show:

- 78/100 steps had zero within-group reward standard deviation
- the same 78/100 steps had zero gradient norm
- schema reward was always valid and therefore constant
- average completion length fell from 17.54 to 14 tokens

GRPO can only rank candidates when the group contains behaviorally different
outputs with different rewards. Most groups contained equivalent outputs.

### 4. Reward magnitude and state frequency favored resolution

Expert state distribution:

- assignment states/actions: 28%, mean dense reward `0.29`
- start-work states/actions: 28%, mean dense reward `0.26`
- resolution states/actions: 44%, mean dense reward `0.68`

When occasional diverse candidates appeared, high-reward resolution examples
produced the strongest updates. Initial-state groups often contained four
identical assignments and supplied no counter-gradient. The small model learned
the global shortcut “always resolve.”

### 5. GRPO trained only on expert-reconstructed states

The 500 prompts are states along successful expert trajectories. Evaluation
quickly enters model-created no-progress states that are absent from this
training distribution. Repeating a failed action leaves the observation nearly
unchanged, and the policy had no learned recovery behavior.

### 6. There was no safe SFT anchor

GRPO v1 used `beta=0`. Directly enabling KL in the current PEFT setup would use
the adapter-disabled base Qwen model as TRL's reference, not the SFT policy.
A correct KL-anchored design should merge SFT into the reference base or use a
separate frozen SFT reference in a trainer version that supports it. This is a
future engineering task, not something to enable blindly.

### 7. The model and task are small but not trivial

Qwen3-0.6B is inexpensive and suitable for demonstrating the pipeline, but
conditional multi-step control is harder than producing JSON. A larger model
may help only after data leakage, reward variance, and evaluation gates are
fixed.

## Recovery implementation now in the repository

### Neutral-v2 data

- Neutral observations are now the generation default.
- The rule expert can parse neutral ticket fields and completes hard episodes.
- Validation rejects guided next-action hints by default.
- A full local generation test produced 3,500 unique, hint-free rows across 420
  completed expert episodes with no cross-split duplicates.

### Neutral-v2 SFT

- `training/sft_neutral_config.json` points to new dataset/model repositories.
- Learning rate is reduced from `2e-4` to `1e-4`.
- SFT refuses guided rows when `require_neutral_observations` is enabled.
- A complete neutral rollout and absolute go/no-go gate are required before RL.

### GRPO-v2 canary

- It starts again from neutral-v2 SFT, never from GRPO v1.
- It runs only 20 optimizer steps.
- Assignment, start-work, and resolution progress receive equal reward.
- Schema reward is removed because valid schema was already constant.
- Temperature and repetition penalty encourage candidate diversity.
- Learning rate is reduced to `1e-6`.
- The run fails its signal gate if more than 50% of groups have identical
  rewards.
- A candidate-versus-baseline gate rejects return or collapse regression.

The canary remains experimental. Do not scale it until both gates pass.

## What is resume/interview worthy today

Accurate claims:

- Built a reproducible OpenEnv-compatible Jira workflow environment with
  isolated episodes, seeded tasks, dependency constraints, and dense rewards.
- Generated and validated 3,500 procedural expert decisions with disjoint seed
  splits and published model/data artifacts on Hugging Face.
- Implemented 4-bit QLoRA SFT and online grouped policy optimization against an
  executable environment, including checkpoint recovery and held-out rollout
  evaluation.
- Created behavioral audits that detected action collapse and traced it to
  guided-prompt leakage, zero-variance reward groups, and stage-imbalanced
  reward shaping.

Do not claim yet:

- that GRPO improved the agent
- that the agent completes Jira workflows autonomously
- that the 100% one-step metric represents real-world accuracy
- that the environment is a production Jira replacement

The negative result is still valuable engineering evidence because the
evaluation and audit prevented a false success claim.

## Future work after the prepared canary

1. Add genuinely on-policy state collection or train on model-created recovery
   states, not only expert states.
2. Merge the SFT policy into the reference base before KL-regularized GRPO.
3. Log action distributions for every candidate group during training.
4. Add an early-stopping callback for consecutive zero-variance groups rather
   than only a post-run gate.
5. Evaluate three random seeds and report confidence intervals.
6. Add adversarial queues, new workflow topologies, paraphrased observations,
   and out-of-distribution ticket counts.
7. Compare 0.6B against a 1.5B–3B model only after the pipeline gates pass.
8. Add a merged deployable adapter or inference composition strategy for any
   future KL-anchored two-adapter design.

See `docs/TOMORROW_CHECKLIST.md` for the exact next commands.
