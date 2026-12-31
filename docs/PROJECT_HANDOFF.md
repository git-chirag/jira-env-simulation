# JiraRL Project Handoff

For the recommended reading order and exact Colab-to-source mapping, begin with
[`START_HERE.md`](../START_HERE.md).

## Executive status

> **Update, 2026-12-31:** the recommended model is now RL v5
> (`chirag070901/jirarl-qwen3-0.6b-rl-v5`), trained from SFT-v3. It is the
> first RL model here to beat its starting model. See
> [`reports/rl_v5/README.md`](../reports/rl_v5/README.md). The text below describes
> the project before SFT-v3.

JiraRL is a working, OpenEnv-compatible Jira workflow environment plus a
reproducible LLM training and evaluation pipeline. It includes isolated
episodes, procedural tasks, structured actions, executable rewards, neutral
expert-data generation, 4-bit QLoRA SFT, environment-backed GRPO, Hugging Face
publishing, and behavioral promotion gates.

The current recommended policy is the neutral-v2 SFT adapter. On the project's
held-out, in-distribution procedural benchmark it completed 60/60 episodes,
made 500/500 productive transitions, emitted no invalid actions, and followed
the minimum expected workflow lengths. These are strong benchmark results, but
they are not a claim of production Jira generalization because train and test
still share the same observation grammar and workflow family.

GRPO has not demonstrated improvement:

- GRPO v1 regressed and collapsed to `resolve_ticket`.
- GRPO v2 exactly matched SFT because all 20 candidate groups had zero reward
  variance and all 20 optimizer steps had zero gradient.

The project is therefore successful as an environment, SFT system, evaluation
framework, and auditable RL experiment. The ongoing research goal is an
out-of-distribution benchmark and failure-state training that creates genuine
headroom for reinforcement learning.

## Architecture

```mermaid
flowchart LR
    Agent["LLM or rule policy"] -->|"structured Jira action"| Env["JiraTaskEnvironment"]
    Env -->|"observation, reward, done, metadata"| Agent
    Env --> Store["isolated episode state"]
    Env --> Grader["transition grader"]
    Expert["neutral rule expert"] --> Data["validated HF trajectories"]
    Data --> SFT["Qwen3-0.6B QLoRA SFT"]
    SFT --> GRPO["four-candidate GRPO"]
    GRPO --> Env
    SFT --> Eval["held-out neutral rollouts"]
    GRPO --> Eval
    Eval --> Gates["collapse and promotion gates"]
```

### Runtime components

- `server/jira_environment.py` owns legal transitions, ticket state, rewards,
  neutral/guided observations, and termination.
- `server/episode_store.py` isolates concurrent agent episodes.
- `server/app.py` provides OpenEnv and REST-style interaction routes.
- `tasks/definitions.py` defines easy, medium, and hard workflows.
- `tasks/scenarios.py` creates reproducible scenario variants from seeds.
- `tasks/graders.py` scores the actual transition caused by an action.
- `models.py` defines the structured API and action schemas.

### Training and evaluation components

- `prepare_training_data.py` generates expert trajectories; neutral mode is the
  safe default.
- `validate_training_data.py` checks schemas, split isolation, duplicates,
  rewards, visible ticket IDs, and guided-hint leakage.
- `training/sft.py` trains the QLoRA adapter and can require neutral prompts.
- `training/evaluate_sft_rollouts.py` executes complete held-out episodes.
- `training/grpo.py` samples candidates and scores them in the environment.
- `training/analyze_rollouts.py` detects action collapse and missing GRPO signal.
- `training/check_rollout_gate.py` rejects weak or repetitive SFT policies.
- `training/check_improvement_gate.py` distinguishes improvement, an exact
  baseline match, and regression before any longer RL run.

## Experiment chronology

| Stage | Purpose | Result |
| :--- | :--- | :--- |
| Guided SFT v1 | Establish QLoRA pipeline | Misleading one-step score; neutral rollout failed |
| GRPO smoke test | Verify five optimizer steps execute | Infrastructure passed; not a quality test |
| GRPO v1, 100 steps | First environment-backed RL run | Regressed and collapsed to resolution |
| Neutral-v2 data | Remove next-action clues | 3,500 hint-free decisions, no split duplicates |
| Neutral-v2 SFT | Learn workflow from visible state only | 60/60 neutral episodes completed |
| GRPO-v2 canary, 20 steps | Decide whether a long run is justified | Exact SFT match, zero variance, zero gradients |

## Published artifacts

| Artifact | Hugging Face repository | Status |
| :--- | :--- | :--- |
| Guided v1 data | `chirag070901/jira-agent-trajectories` | Historical/leaky representation |
| SFT v1 | `chirag070901/jirarl-qwen3-0.6b-sft` | Historical weak neutral policy |
| GRPO v1 | `chirag070901/jirarl-qwen3-0.6b-grpo` | Archived regression |
| Neutral-v2 data | `chirag070901/jira-agent-trajectories-neutral-v2` | Current dataset |
| Neutral-v2 SFT | `chirag070901/jirarl-qwen3-0.6b-sft-neutral-v2` | Former recommended policy |
| GRPO-v2 canary | `chirag070901/jirarl-qwen3-0.6b-grpo-v2-canary` | Exact-match/no-op canary |

Local audits are stored under `reports/grpo_v1/` and `reports/grpo_v2/`.

## Results

### Guided SFT v1 and the leakage diagnosis

The original 500-row one-step test reported 100% normalized action matching.
Train/test seeds and exact rows were disjoint, but every prompt contained a
`Recommended focus` ticket and explicit next-move language. This was target
leakage through representation rather than literal row duplication.

When those hints were removed during neutral evaluation, SFT v1 completed 0/60
episodes. It made only 42 productive transitions out of 660 and never emitted
`start_work`.

### GRPO v1

GRPO v1 started from that weak policy. Its dense reward was stage-imbalanced,
schema reward was constant, 78/100 groups had zero reward variance, and 78/100
steps had zero gradients. The few effective updates favored the more frequent,
higher-reward resolution stage.

| Metric | SFT v1 | GRPO v1 |
| :--- | ---: | ---: |
| Completion rate | `0.0` | `0.0` |
| Mean return | `0.334333` | `0.154` |
| Productive transition rate | `0.063636` | `0.004545` |
| Dominant action rate | `0.722727` | `1.0` |

GRPO v1 selected `resolve_ticket` on all 660 evaluation steps and actually
resolved only three tickets. It is an intentionally preserved negative result.

### Neutral-v2 SFT

The v2 dataset removed recommended-ticket and next-action clues. Generation,
validation, and SFT each independently reject guided hints.

Training:

| Metric | Value |
| :--- | ---: |
| Train examples | `2500` |
| Validation examples | `500` |
| Reserved test examples | `500` |
| Epochs | `2` |
| Train loss | `0.074287` |
| Validation loss | `0.000807` |
| Mean token accuracy | `0.999704` |

Token accuracy is not task accuracy. The decisive result came from executing
complete neutral episodes:

| Metric | Neutral-v2 SFT |
| :--- | ---: |
| Episodes completed | `60/60` |
| Completion rate | `1.0` |
| Mean episode return | `3.773667` |
| Invalid-action rate | `0.0` |
| Productive transitions | `500/500` |
| Mean steps | `8.333333` |

Per difficulty, easy tasks used 3 steps, medium used 8, and hard used 14. The
action distribution was 140 assignments, 140 starts, and 220 resolutions—the
expected stage distribution rather than collapse.

### GRPO-v2 canary

The v2 canary started from neutral-v2 SFT, used balanced productive-transition
rewards, removed constant schema reward, sampled four candidates, and ran for
20 optimizer steps.

It exactly matched SFT on all 60 evaluation episodes and all 500 transitions.
This was not an RL improvement. Trainer logs showed:

- zero reward standard deviation on 20/20 groups
- zero gradient norm on 20/20 steps
- entropy of approximately `0.002359`
- identical SFT and GRPO rollout metrics

GRPO ranks candidates within a group. When all candidates receive the same
reward, their relative advantages are zero and the optimizer has no direction.
The canary therefore correctly prevented an unjustified long run.

## What worked and what did not

### Worked

- Stateful environment and typed API contract
- Episode isolation and seeded reproducibility
- Hint-free procedural data generation and leakage validation
- Resource-efficient QLoRA training on Colab
- Neutral-v2 SFT on the current procedural distribution
- Environment-level evaluation and raw trajectory storage
- GRPO execution, checkpointing, and behavioral diagnostics
- Automated detection of action collapse and zero-gradient saturation

### Not established yet

- Generalization to paraphrased or structurally new workflows
- Positive GRPO improvement over a capable SFT baseline
- Production Jira integration, authorization, persistence, or human approvals
- Robustness across several model/training seeds

## How to explain the current state

A concise, accurate explanation is:

> I built a Jira workflow environment and trained a Qwen3-0.6B agent with QLoRA.
> An early guided benchmark leaked the next action, so I replaced it with
> hint-free observations and complete held-out episodes. The resulting SFT model
> completed all 60 in-distribution test episodes with zero invalid actions. A
> first GRPO run collapsed, while a redesigned canary exactly matched SFT but
> produced zero gradients because the benchmark was already saturated. The
> project is ongoing: I am building an out-of-distribution suite and collecting
> model failure states to create meaningful RL headroom.

## Resume suitability

Yes, this is a strong resume project when described honestly. Its value comes
from the complete agent-training system and the quality of the evaluation—not
from pretending GRPO improved the model.

Recommended title:

**JiraRL — Environment-Backed Training and Evaluation for LLM Agents**

Defensible bullets:

- Built a seeded OpenEnv/FastAPI Jira simulator with isolated episodes,
  structured actions, dependency constraints, and executable rewards.
- Generated and validated 3,500 hint-free expert decisions with disjoint
  splits, publishing reproducible datasets and QLoRA adapters to Hugging Face.
- Fine-tuned Qwen3-0.6B with 4-bit QLoRA, achieving 60/60 completed held-out
  in-distribution episodes, 500/500 productive transitions, and zero invalid
  actions.
- Implemented environment-backed GRPO, checkpoint recovery, behavioral audits,
  and promotion gates; diagnosed action collapse and zero-gradient saturation
  from raw trajectories and trainer statistics.
- Ongoing: developing out-of-distribution workflows and model-generated
  recovery data to measure and improve generalization.

Do not claim that GRPO improved performance or that 100% on this procedural
benchmark equals production accuracy.

## Continuation roadmap

1. Freeze the present test split and preserve all SFT/GRPO artifacts.
2. Add an untouched OOD suite with paraphrased observations, shuffled ticket
   order, new ticket counts, new dependency graphs, partial states, priority/SLA
   conflicts, and failed-action recovery states.
3. Evaluate the rule expert, base model, neutral-v2 SFT, and GRPO-v2 canary on
   identical OOD episodes.
4. Collect SFT failures and label the correct recovery action.
5. Train SFT-v3 on a mixture of original expert and failure/recovery examples.
6. Retry a short GRPO canary only where candidate actions and rewards vary.
7. Permit a long GRPO run only when reward variance and gradients are regularly
   non-zero and the canary improves an untouched validation benchmark.
8. Run several seeds, report variation, and finish a short demo and model card.

See `docs/TOMORROW_CHECKLIST.md` for a practical continuation checklist and
`docs/INTERVIEW_PREP.md` for detailed questions and answers.
