# OOD suite v1

An evaluation-only test set that moves away from the training generator in
wording, queue size, dependency shape, partial progress, competing urgent work,
and recovery from a rejected action. The transition rules and rewards are the
ordinary ones.

**First result: neutral-v2 SFT completes 20 of 70 OOD episodes (95% interval 19%
to 40%), against 10 of 10 familiar ones.** This is a sample of the first 10
episodes per family, not the full 280.

## Why it was needed

Ignore IDs, titles, and owner names, and all 500 expert decisions in the
original test split repeat a state found in the 100 training seeds per task used
for SFT. Those seeds contain only 95 distinct states. The original 60/60 result
therefore says little about unfamiliar queues.

## What is in it

There are 40 episodes per family, using seeds 100000 to 100039. Seeds
100000 to 100199 are reserved for final tests; use 90000 to 90199 (`ood_dev`)
while debugging.

| Family | What changes | Expert decisions whose state was seen in training |
| :--- | :--- | ---: |
| `wording` | Four new text formats, new titles, owners, 4-digit IDs, irrelevant notes | 380/380 |
| `queue_size` | 2, 4, 6, 9, or 12 tickets instead of 3, 5, or 7 | 0/551 |
| `dependency_shape` | Chain, diamond, fan-in, two chains, or a minor ticket blocking the urgent one | 0/535 |
| `partial_state` | Work half done, including tickets in progress with no owner | 11/400 |
| `priority_conflict` | Two to four urgent tickets at once | 0/536 |
| `recovery` | Off-expert progress, then a rejected action and its result shown | 127/212 |
| `combined` | All of the above; half the episodes open with a rejected action | 0/672 |

Overlap is measured against all 1,000 training seeds per task, not just the 100
used. `wording` reuses familiar queues on purpose, so a drop there can only come
from the text. `recovery` starts from the training templates, so many of its
states are familiar; the failure notice is what is new.

Step budgets allow about 10% wasted actions, with a minimum of two.

## Scripted baselines

Completed episodes with Wilson 95% intervals:

| Group | rule_state | rule_text | random |
| :--- | ---: | ---: | ---: |
| in_distribution | 40/40 (91% to 100%) | 40/40 (91% to 100%) | 0/40 (0% to 9%) |
| wording | 40/40 (91% to 100%) | 0/40 (0% to 9%) | 0/40 (0% to 9%) |
| queue_size | 40/40 (91% to 100%) | 40/40 (91% to 100%) | 0/40 (0% to 9%) |
| dependency_shape | 40/40 (91% to 100%) | 40/40 (91% to 100%) | 0/40 (0% to 9%) |
| partial_state | 40/40 (91% to 100%) | 40/40 (91% to 100%) | 0/40 (0% to 9%) |
| priority_conflict | 40/40 (91% to 100%) | 40/40 (91% to 100%) | 0/40 (0% to 9%) |
| recovery | 40/40 (91% to 100%) | 40/40 (91% to 100%) | 0/40 (0% to 9%) |
| combined | 40/40 (91% to 100%) | 0/40 (0% to 9%) | 0/40 (0% to 9%) |
| **OOD overall** | 280/280 (99% to 100%) | 200/280 (66% to 76%) | 0/280 (0% to 1%) |

- `rule_state` applies the expert's rules to the true state. It shows that every
  episode is solvable, and it is the reference for model returns. Its mean OOD
  return is 4.93 (95% bootstrap interval 4.75 to 5.10).
- `rule_text` is the same expert reading what a model reads. It scores zero on
  new wording because its parser knows one format, not because the queues are
  harder.
- `random` picks valid actions at random.

A perfect `rule_state` score means the suite is not hard for hand-written rules.
It is hard for the models, as shown next.

## Models, first 10 episodes per family

| Group | Base Qwen3-0.6B | Neutral-v2 SFT | SFT 95% interval |
| :--- | ---: | ---: | ---: |
| in_distribution | 0/10 | 10/10 | 72% to 100% |
| wording | 0/10 | 0/10 | 0% to 28% |
| queue_size | 0/10 | 9/10 | 60% to 98% |
| dependency_shape | 0/10 | 1/10 | 2% to 40% |
| partial_state | 0/10 | 0/10 | 0% to 28% |
| priority_conflict | 0/10 | 1/10 | 2% to 40% |
| recovery | 0/10 | 9/10 | 60% to 98% |
| combined | 0/10 | 0/10 | 0% to 28% |
| **OOD overall** | **0/70** | **20/70** | **19% to 40%** |

- SFT always writes valid actions. It fails by choosing moves the environment
  rejects and repeating them: starting or resolving blocked or unowned tickets.
- Every base output was rejected because it wrote the ticket ID as a string
  (`"8815"`) instead of a number. Base therefore measures the output format here,
  not whether it understands the queue.
- With 10 episodes per family, individual family rates are rough.

These ran on CPU with the 4-bit weights unpacked to float32. That setup
reproduced 50 of 50 decisions from the published GPU run
(`python -m training.check_model_loading --device cpu`). Loading the base model
at full precision does not: the adapter then fails familiar episodes. Metrics are
in [`models_10_per_family.json`](models_10_per_family.json).

## Before comparing returns

These results predate the neutral-API change (#1) and the priority-reward fix
(#2), both open when this was written. In a trial merge of
both, the expert rows were identical and only the random baseline's mean OOD
return moved, from 0.79 to 0.68.

Rerun every policy with a new output directory after the scoring code changes:
the evaluator refuses to mix saved episodes from different scoring code, and
`summary.json` records a hash of that code.

## Not covered

- Tickets assigned to the wrong person: the environment has no reassign action.
- Explicit SLA deadlines: the observation has never shown ticket age. Several
  urgent tickets at once do force some of them past the hidden three-step limit.

## Reproduce

```bash
python -m training.ood_overlap --episodes-per-family 40
python -m training.evaluate_ood_rollouts --policies scripted --output-dir outputs/ood
python -m training.evaluate_ood_rollouts --policies all --output-dir outputs/ood-models
```
