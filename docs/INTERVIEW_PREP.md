# JiraRL Interview Preparation

## One-minute project explanation

I built an OpenEnv-compatible Jira workflow simulator for training and
evaluating language-model agents. The environment owns ticket state,
dependencies, legal transitions, episode isolation, and dense rewards. I
generated seeded expert trajectories, trained a Qwen3-0.6B QLoRA adapter, and
then connected GRPO directly to the executable environment. The first offline
metric looked perfect, but a neutral end-to-end benchmark exposed action
collapse. I audited raw trajectories and trainer logs, found guided-prompt
leakage and 78% zero-variance GRPO groups, and added neutral data generation,
balanced rewards, and automated promotion gates. The main result is a
reproducible agent-training system plus an honest diagnosis of why the first RL
policy regressed.

## Questions and answers

### Why build an environment instead of fine-tuning directly on Jira examples?

Supervised examples teach imitation but cannot verify whether an action is legal
or whether a sequence completes the workflow. The environment executes actions,
owns state, and supplies consequences, enabling episode-level evaluation and RL.

### Why does FastAPI not own the training loop?

FastAPI is the external integration boundary. Training and evaluation call the
same `JiraTaskEnvironment` in-process to avoid HTTP overhead while preserving
identical state transitions and rewards.

### Why are episode IDs necessary?

Without them, concurrent agents would share one mutable global environment and
overwrite each other's tickets. An episode ID maps each client to isolated
server-side state.

### What did the agent control?

It selected an action, target ticket, and action-specific arguments such as an
assignee, comment, priority, or reason. The environment—not the agent—validated
prerequisites and changed ticket state.

### Why use QLoRA?

QLoRA keeps the frozen base model quantized to four bits and trains only small
LoRA matrices. That made SFT and GRPO feasible on a free Colab GPU and produced
small adapters that could be published independently.

### What is the difference between SFT and GRPO here?

SFT learns from one expert answer per state. GRPO samples multiple answers from
the current policy, executes them in the environment, compares their rewards,
and adjusts the policy toward relatively better candidates.

### Why was 92% token accuracy not 92% task accuracy?

Token accuracy measures teacher-forced next-token agreement. It does not execute
the predicted action, validate the sequence, or measure episode completion.

### Was the 100% one-step SFT result data leakage?

There was no exact train/test row overlap; the seed splits were disjoint. But it
was target leakage through representation: every prompt contained a recommended
ticket and explicit next-move hint, and test prompts used the same template.

### What did the neutral benchmark reveal?

SFT produced valid JSON but repeated `assign_ticket` and never emitted
`start_work`. It completed 0/60 episodes. This distinguished formatting ability
from workflow competence.

### Why did GRPO regress?

Seventy-eight percent of training groups had identical rewards and zero
gradients. Resolution states were also more frequent and had much larger dense
rewards. The few effective updates pushed the small model toward the global
shortcut `resolve_ticket`, which it emitted on every evaluation step.

### Why not simply increase GRPO steps?

Longer training would amplify the same bad signal. The correct response is to
fix data, diversity, reward balance, and evaluation gates before scaling.

### Why was schema reward unhelpful?

Every sampled completion was already schema-valid, so schema reward had zero
variance. A constant reward cannot rank candidates or create a GRPO advantage.

### Why not set a non-zero KL coefficient immediately?

With the current PEFT arrangement, TRL disables the adapter to obtain a
reference, which would reference base Qwen rather than the SFT policy. A proper
SFT anchor requires merging SFT into the base or using a separate frozen SFT
reference.

### What makes the new reward safer?

The v2 canary gives equal reward to the three productive workflow transitions:
assignment, starting work, and resolution. Valid no-ops and administrative
actions receive zero. This removes the numerical preference for resolution.

### How do you prevent another misleading run?

Neutral data validation rejects hints. SFT must pass absolute completion,
progress, diversity, and repetition thresholds. GRPO must pass a reward-variance
gate, and its rollouts must beat the exact SFT baseline before scaling.

### What would you change for production realism?

I would add real Jira schemas through an adapter layer, authentication and
authorization, persistent episode storage, richer workflows, organization-
specific priority policies, human approval boundaries, and privacy-safe logs.

### What is the strongest engineering lesson?

A training job completing is not evidence of learning. Raw trajectories,
behavioral baselines, reward variance, and held-out episodes must be treated as
first-class artifacts.

## Honest resume framing

- Built a seeded, stateful Jira RL environment with isolated REST/OpenEnv
  episodes and executable workflow rewards.
- Generated and validated 3,500 procedural expert actions and implemented
  QLoRA SFT plus environment-backed GRPO on Colab.
- Published reproducible data/model artifacts and added checkpoint recovery,
  held-out rollouts, collapse audits, and automated policy promotion gates.
- Diagnosed RL policy regression using raw action effects and trainer statistics,
  identifying guided-prompt leakage and 78% zero-variance reward groups.

Do not state that GRPO improved performance until a future canary passes.
