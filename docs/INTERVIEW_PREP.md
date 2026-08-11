# JiraRL Interview Preparation

## Project name

**JiraRL — Environment-Backed Training and Evaluation for LLM Agents**

## 30-second explanation

I built a stateful Jira workflow simulator where an LLM selects structured
ticket actions and receives rewards from executable state transitions. I
generated hint-free expert trajectories, fine-tuned Qwen3-0.6B with 4-bit
QLoRA, and evaluated it through complete held-out episodes. The SFT policy
completed all 60 in-distribution neutral episodes with zero invalid actions. I
also implemented GRPO: the first run exposed action collapse, while a safer
canary exposed zero-gradient benchmark saturation. The project is ongoing with
out-of-distribution workflows and failure-state training.

## Two-minute explanation

The environment owns ticket state, dependencies, assignment, status changes,
legal transitions, episode isolation, and rewards. An agent sees a textual Jira
queue and returns an action containing an action name, ticket ID, and any
required parameters. FastAPI exposes the environment externally, while training
calls the same state machine in-process for speed.

The original supervised dataset accidentally included a recommended ticket and
an explicit next-move hint. That produced a misleading one-step score. I added
neutral observations, leakage validation, disjoint seeded splits, and complete
episode evaluation. A fresh QLoRA SFT adapter then completed 60/60 neutral test
episodes and made 500/500 productive transitions.

I connected GRPO directly to the executable environment. GRPO v1 regressed
because most groups had no reward variance and the few effective updates were
biased toward resolution. After balancing rewards and starting from the new
SFT model, a 20-step canary matched SFT exactly—but all groups still had zero
reward variance and every gradient was zero because SFT had saturated the
benchmark. I stopped the long run and made the result auditable instead of
claiming an RL improvement. The next phase adds OOD workflows and model-created
failure states so reinforcement learning has real headroom.

## Core questions and answers

### What problem does the project solve?

It provides a controllable environment for training and evaluating operational
LLM agents on multi-step ticket workflows instead of relying only on one-shot
text similarity.

### Why use an environment instead of only SFT examples?

SFT teaches imitation. The environment verifies whether the selected ticket and
action are legal, applies the transition, exposes the next state, and measures
whether the complete workflow succeeds.

### What does the agent control?

It selects the action, ticket ID, and action-specific parameters such as an
assignee, priority reason, or comment. The environment—not the model—owns status
transitions, prerequisite checks, dependencies, and termination.

### Why are episode IDs necessary?

They isolate mutable state. Without episode IDs, concurrent agents would update
one global Jira queue and corrupt each other's trajectories.

### Why call the environment in-process during training?

FastAPI is the external integration boundary. In-process calls avoid HTTP
overhead while using exactly the same transition and reward implementation.

### Why QLoRA?

The base model remains quantized to four bits while small LoRA parameters are
trained. This made the work feasible on a free Colab GPU and kept the published
adapters compact.

### What was wrong with the first 100% SFT result?

There was no exact train/test row overlap, but the prompt itself contained a
recommended ticket and explicit next-action language. This was target leakage
through representation. Complete neutral episodes exposed that SFT v1 had not
learned the workflow.

### How was leakage fixed?

Neutral generation exposes only ticket facts such as status, assignee,
priority, and dependencies. Dataset validation and the SFT loader independently
reject recommendation and next-action markers. The new evaluation also forces
neutral observations.

### What did neutral-v2 SFT achieve?

It completed 60/60 held-out in-distribution episodes, made 500/500 productive
transitions, produced zero invalid actions, and used the expected minimum action
counts for easy, medium, and hard workflows.

### Does that mean the model has 100% real-world Jira accuracy?

No. The held-out seeds change ticket details, but the train and test sets share
the same observation grammar and workflow family. The result proves strong
in-distribution procedural performance. OOD evaluation is still required.

### What happened in GRPO v1?

The starting SFT policy was weak, schema reward was constant, 78% of groups had
zero reward variance, and resolution states were more frequent and received
larger dense rewards. The few effective gradients pushed the policy toward the
shortcut `resolve_ticket`, which it emitted on every evaluation step.

### Did GRPO v2 fail?

It did not regress, but it did not learn. It exactly matched SFT because 20/20
candidate groups had identical rewards and 20/20 optimizer steps had zero
gradients. The correct classification is `matched_baseline`: stable but no
measurable RL benefit.

### How can a training job run but learn nothing?

GRPO compares candidates within each prompt group. If rewards are equal, every
relative advantage is zero. Backpropagation runs, but the optimizer receives a
zero policy gradient.

### Why not run more GRPO steps?

Increasing duration does not fix missing candidate or reward diversity. The
canary existed to test the prerequisites for a longer run. A long run becomes
reasonable only after harder states produce differing actions, rewards, and
non-zero gradients.

### Why is the negative GRPO result valuable?

It demonstrates experimental discipline. The raw trajectories and trainer
statistics prevented a misleading claim, identified two different RL failure
modes, and produced automated gates that protect future runs.

### What would you do next?

I would add paraphrased observations, shuffled queues, new ticket counts and
dependency graphs, partial workflows, priority/SLA conflicts, and recovery
states. I would evaluate SFT first, label its failures, retrain on a mixture of
expert and recovery examples, and retry GRPO only on states with reward
variance.

### What would production integration require?

A real Jira adapter, authentication and authorization, persistent episode and
audit storage, organization-specific workflows, privacy-safe logging, human
approval boundaries, rate limiting, and rollback behavior.

### What was the strongest lesson?

Training completion, low loss, and token accuracy are not evidence of agent
competence. Executed trajectories, held-out episodes, candidate reward variance,
and gradient statistics must be first-class experiment artifacts.

## How to explain the current project state

Use this wording:

> The environment and neutral SFT pipeline are complete. The current SFT model
> solves the held-out procedural benchmark, while GRPO has not yet shown a
> positive improvement: v1 collapsed and v2 had zero gradients because the
> benchmark was saturated. I am extending the project with OOD workflows and
> model-generated recovery states before attempting another long RL run.

## Resume bullets

- Built a seeded OpenEnv/FastAPI Jira simulator with isolated episodes,
  structured actions, dependency constraints, and executable transition
  rewards.
- Generated and validated 3,500 hint-free procedural expert decisions with
  disjoint splits and published reproducible datasets and adapters to Hugging
  Face.
- Fine-tuned Qwen3-0.6B using 4-bit QLoRA, achieving 60/60 completed held-out
  in-distribution episodes, 500/500 productive transitions, and zero invalid
  actions.
- Implemented environment-backed GRPO, checkpoint recovery, raw rollout audits,
  and automated promotion gates; diagnosed action collapse and zero-gradient
  saturation from trainer statistics.
- Ongoing: developing out-of-distribution workflows and model-generated
  recovery data to evaluate and improve policy generalization.

## Claims to avoid

- “GRPO improved the agent.”
- “The agent has 100% real-world Jira accuracy.”
- “The model is production ready.”
- “The v1 one-step result proved task understanding.”

## Is it still a good resume project?

Yes. It combines backend state management, API design, procedural data,
resource-efficient fine-tuning, reinforcement-learning infrastructure,
evaluation design, model publishing, and failure analysis. The honest ongoing
status strengthens the story: you found and corrected a misleading benchmark,
produced a capable SFT baseline, and stopped an unjustified RL run using direct
optimization evidence.
