# Varied training journeys, for SFT-v3

The original expert data teaches one journey per difficulty. This adds a
generator for varied journeys, including recovery from mistakes, and mixes them
with the original neutral examples. SFT-v3 was then trained on it and published as
`chirag070901/jirarl-qwen3-0.6b-sft-v3`.

## How alike the journeys were

Both columns are 300 training journeys. Full numbers are in
[`diversity.json`](diversity.json).

| | Original | Varied |
| :--- | ---: | ---: |
| Distinct action sequences | 14 | 274 |
| Share taken by the most common sequence | 33% | 2% |
| Distinct lengths | 3 (3, 8, 14 steps) | 34 (3 to 36 steps) |
| Queue sizes | 3, 5, 7 | 3, 5, 7, 8, 10, 11 |
| Dependency shapes | 1 | 90 |
| Distinct starting states | 6 | 248 |
| Urgent tickets in the queue | always 1 | 0 to 10 |
| Journeys containing a mistake | 0 | 166 |
| Observation formats | 1 | 5, plus freeform layouts |
| Priority guessed correctly from the title alone | 100% | 35% |

A state ignores IDs, titles, and owner names. The last row is a shortcut in the
original data: each priority had its own list of titles.

## The current model has room to learn from this

Neutral-v2 SFT gets 500/500 decisions right on the original test. On 160 randomly
chosen varied validation decisions it gets 49 right (31%, 95% interval 24% to
38%). This was 4-bit weights on a CPU, one decision at a time, and any correct
move on an equally urgent ticket counted as right.

| Decisions | Right |
| :--- | ---: |
| Original text format | 23/52 |
| New text formats that training includes | 26/101 |
| New text format kept for validation | 0/7 |
| Right after a mistake | 12/23 |
| Not after a mistake | 37/137 |

So unfamiliar queues cause errors even in the familiar format, and unfamiliar
text makes it worse. Answers are in
[`sft_neutral_v2_decisions.json`](sft_neutral_v2_decisions.json).

## What is in the dataset

| Split | Original neutral rows | Varied rows | Varied rows right after a mistake |
| :--- | ---: | ---: | ---: |
| train | 2,500 | 6,967 | 1,244 |
| validation | 500 | 632 | 93 |
| test | 500 | 0 | 0 |

- **Mistakes** are made for real in the environment: skipping a step, touching a
  blocked ticket, repeating finished work, using an unknown ID, working out of
  priority order, or needless comments and priority changes. Some repeat several
  times in a row. Only the expert's next decision is a training target.
- **At most six decisions per journey** are kept, because neighbouring decisions
  in a long queue are near copies.
- **Validation** also uses a text format and a kind of dependency graph that
  training never sees. It contains no state that training has.
- **Actions** are still only assign, start, and resolve. The expert never
  comments or changes priority, so neither does the data.

## Coverage of what the current model gets wrong

On the harder suite neutral-v2 SFT mostly fails on dependencies, several urgent
tickets, half-done work, and new wording. The first version of this data was thin
on some of these, so journeys now sometimes stress one of them, and a freeform
format draws new labels, order, and separators for each journey.

| Situation in a varied training row | First version | Now |
| :--- | ---: | ---: |
| All varied rows | 5,146 | 6,967 |
| A blocked ticket is in the queue | 2,963 | 4,579 |
| A blocked ticket outranks the right one | 1,041 | 2,375 |
| Several urgent tickets can be worked on | 636 | 1,635 |
| A started ticket without an assignee is in the queue | 1,103 | 2,596 |
| The right move is to assign started work | 293 | 1,018 |
| New text format | 3,194 | 4,537 |

A row can count in several lines. Only the suite's group scores guided this, not
its scenarios. Even so, those scores have now influenced training, so report
SFT-v3 on episodes beyond the first ten per group as well.

## Separation from the harder test suite

Checked on the written files against both reserved suite ranges (`ood_dev` and
`ood_test`, all 200 seeds of each family). Varied rows contain:

- no suite seed, and no state on the expert's path through the suite
- no identical observation, and no suite title, owner name, or note
- no shared run of five words in the new text formats

Queue sizes 2, 4, 6, 9, and 12, and every dependency graph the suite can build,
are never generated. States that matched the suite by chance were dropped (277
in training). The original neutral rows are unchanged, so their known overlap
with the suite's `wording` and `recovery` families remains.

The project's own observation format is used in both, as it was before.

## Reproduce it locally

No GPU or account is needed. About 30 seconds in total.

```bash
pip install -r requirements.txt
python -m training.varied_journeys --output-dir data/varied-v3
python -m training.journey_diversity --data-dir data/varied-v3
python -m unittest tests.test_varied_journeys -v
```

## Train SFT-v3 on a free Colab T4 (not run yet)

`training/sft_v3_config.json` keeps the neutral-v2 model and LoRA settings. For
short sessions it evaluates on 320 fixed validation rows and, every 50 of about
1,184 steps, uploads a full checkpoint to the model repository. That needs a
write-capable Hugging Face token. The first run creates the public repository
`chirag070901/jirarl-qwen3-0.6b-sft-v3`; the dataset itself is not uploaded.

```bash
hf auth login   # once, to save the token on this Mac
colab new -s sft3 --gpu T4
colab upload -s sft3 ~/.cache/huggingface/token /content/hf_token
colab exec -s sft3 --timeout 0 -f training/colab_sft_v3.py
colab stop -s sft3
```

If the session ends early, run the same four commands again. Training continues
from the last uploaded checkpoint, losing at most about 50 steps. After a resume
the adapter kept at the end can be the last one instead of the one with the
lowest validation loss, because older checkpoints are lost with the session.

Then compare it with neutral-v2, in this order:

```bash
python -m training.evaluate_varied_decisions --adapter chirag070901/jirarl-qwen3-0.6b-sft-v3
python -m training.evaluate_sft_rollouts --config training/sft_v3_rollout_config.json
python -m training.evaluate_ood_rollouts --config training/ood_eval_v3_config.json --policies all --episodes-per-family 10
```

Ten episodes per family are the ones behind neutral-v2's 20 of 70, so that is the
fair first comparison. Drop the flag afterwards to score both on all 280.

Promote SFT-v3 only if it improves the harder suite and still completes 60/60 on
the original benchmark.
