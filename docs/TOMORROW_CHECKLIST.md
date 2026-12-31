# Continue JiraRL Later

If you first need to reconstruct how the current system works, follow the
reading and code-tracing order in [`START_HERE.md`](../START_HERE.md).

> **Update, 2026-12-31:** the work planned below led to SFT-v3 and then RL v5.
> RL v5 (`chirag070901/jirarl-qwen3-0.6b-rl-v5`) is the
> recommended model. See [`reports/rl_v5/README.md`](../reports/rl_v5/README.md).
> The rest of this page is the plan as it stood before that.

The neutral-v2 recovery experiment is complete. Do not repeat the guided SFT,
GRPO v1, or a longer GRPO-v2 run. The next phase is evaluation design and
failure-state learning.

## Current checkpoint

- Dataset: `chirag070901/jira-agent-trajectories-neutral-v2`
- Recommended model: `chirag070901/jirarl-qwen3-0.6b-sft-neutral-v2`
- GRPO canary: `chirag070901/jirarl-qwen3-0.6b-grpo-v2-canary`
- Neutral SFT: 60/60 episodes, 500/500 productive transitions
- GRPO-v2: exact SFT match, 20/20 zero-variance groups, 20/20 zero gradients
- Decision: keep SFT; do not scale GRPO on the current benchmark

## First thing when resuming

1. Read `docs/PROJECT_HANDOFF.md` and `reports/grpo_v2/audit.md`.
2. Pull the latest repository and run the tests.
3. Create an OOD evaluation branch before changing training data.

```bash
git pull --ff-only
python -m unittest discover -s tests -v
git switch -c codex/ood-evaluation
```

If working in Colab, use a fresh GPU runtime only when model evaluation is
ready. OOD scenario and test development can be done locally without a GPU.

## Phase A — Build the untouched OOD suite

> Built. See [`reports/ood_v1/README.md`](../reports/ood_v1/README.md) for the
> families, overlap check, and scripted baselines. Two items are not covered:
> incorrect assignees (the environment cannot reassign) and explicit SLA text.

Add an evaluation-only scenario layer; do not mix these episodes into the
current train/validation/test generator.

Required variations:

1. Paraphrase the observation grammar with at least three renderer styles.
2. Shuffle ticket order independently of priority.
3. Vary queue sizes beyond the current templates.
4. Generate new acyclic dependency shapes.
5. Start from partially completed and incorrectly assigned workflows.
6. Include multiple ready tickets and priority/SLA conflicts.
7. Include blocked and failed-action recovery states.
8. Add unseen ticket titles, vocabulary, and irrelevant details.

Suggested new files:

- `tasks/ood_scenarios.py`
- `training/evaluate_ood_rollouts.py`
- `training/ood_eval_config.json`
- `tests/test_ood_scenarios.py`

Keep a permanent OOD test seed range that is never used for tuning.

## Phase B — Establish honest baselines

> Scripted baselines are done, and base and neutral-v2 SFT are scored on 10 of 40
> episodes per family. To add the GRPO-v2 canary, append
> it to `models` in `training/ood_eval_config.json`.

Run identical OOD episodes for:

1. The deterministic rule expert
2. Base Qwen3-0.6B
3. Neutral-v2 SFT
4. GRPO-v2 canary

Report:

- completion rate and confidence interval
- mean episode return
- invalid-action rate
- productive-transition rate
- action distribution and repetition
- performance by variation type and difficulty

If neutral-v2 SFT remains near perfect, make the benchmark harder rather than
training again.

## Phase C — Collect failure and recovery data

> Scripted recovery and varied journeys are built: see
> [`reports/varied_v3/README.md`](../reports/varied_v3/README.md).

If SFT fails OOD episodes, store for every failure:

- observation and episode state
- generated action and raw response
- environment effect and reward
- correct expert recovery action
- next recovered state
- variation type that triggered the failure

Create separate train/validation recovery splits. Never move OOD test failures
into training; generate equivalent but seed-disjoint recovery scenarios.

## Phase D — Train SFT-v3 conditionally

> Done with `training/sft_v3_config.json`. The model is `chirag070901/jirarl-qwen3-0.6b-sft-v3`.

Mix original neutral examples with recovery examples so the model does not
forget the basic workflow. Compare SFT-v3 with neutral-v2 SFT on both the old
neutral benchmark and untouched OOD tests.

Promote SFT-v3 only if it improves OOD completion without regressing the current
60-episode benchmark.

## Phase E — Retry GRPO only with headroom

Use states where SFT is uncertain or wrong. Before a long run, a short canary
must show:

- meaningfully different candidate actions
- non-zero reward variance on at least 30–50% of groups
- regularly non-zero gradient norms
- no action collapse
- measurable validation improvement over its exact SFT starting policy

Also add:

- candidate action/reward logging per group
- early stopping after consecutive zero-variance groups
- a correct frozen SFT reference or merged-SFT base before enabling KL
- several random seeds

Only then increase optimizer steps. Duration alone cannot fix zero gradients.

## Phase F — Finish the portfolio package

1. Update README and model cards with OOD results.
2. Add one concise results table covering base, SFT, GRPO v1, and GRPO v2.
3. Record a two-minute demo of one complete episode and one rejected action.
4. Tag a reproducible GitHub release.
5. Keep the resume wording in `docs/INTERVIEW_PREP.md` honest and current.

## Work that is not required yet

- A paid LLM API
- A longer GRPO run on the existing benchmark
- A larger model before OOD failures are understood
- Production deployment or live Jira credentials

The next concrete step is Phase C: new training scenarios for the failure types
found by the OOD suite, generated from separate seeds.
