# RL v5: the first RL model to beat its starting model

RL v5 starts from SFT-v3 and trains with `training/rl_v5_config.json`. It ran for
300 updates on a free Kaggle T4 on 2026-12-29 and 30, at commit `1021ef4`, and
used about 5.8 GPU hours including the final test. The weights are published as
[`chirag070901/jirarl-qwen3-0.6b-rl-v5`](https://huggingface.co/chirag070901/jirarl-qwen3-0.6b-rl-v5).

**It completes more varied journeys than SFT-v3, and is no better on the harder
suite.** It passed the rules fixed before the run, so it is now the recommended
model.

## Final test

Both models played identical episodes, once, after training. The varied and
harder episodes had not been used before. Intervals are paired bootstrap 95%.

| Set | SFT-v3 | RL v5 | Difference |
| :--- | ---: | ---: | ---: |
| New varied journeys completed (1,000) | 69.1% | 76.5% | +7.4 points (+4.9 to +9.9) |
| Varied journeys ending in a repeated move | 28.8% | 17.9% | -10.9 points (-13.7 to -8.3) |
| New harder episodes completed (280) | 77.1% | 76.8% | -0.4 points (-3.2 to +2.5) |
| Original episodes completed (60) | 60/60 | 60/60 | none |
| Original episodes, mean return | 3.764 | 3.724 | -0.040 (-0.069 to -0.015) |

RL v5 completed 123 varied journeys that SFT-v3 did not, and lost 49 that it did.

Harder episodes completed, of 40 per family:

| Family | SFT-v3 | RL v5 |
| :--- | ---: | ---: |
| wording | 18 | 16 |
| dependency_shape | 31 | 31 |
| combined | 7 | 8 |
| queue_size, partial_state, priority_conflict, recovery | 40 each | 40 each |

## Validation during training

200 varied journeys and 60 standard episodes, every 50 updates. All 60 standard
episodes were completed every time.

| Update | Varied completed | Standard return |
| ---: | ---: | ---: |
| 0 (SFT-v3) | 70.0% | 3.770 |
| 50 | 56.5% | 3.747 |
| 100 | 73.5% | 3.759 |
| 150 | 69.5% | 3.782 |
| 200 | 72.5% | 3.731 |
| 250 | 68.5% | 3.782 |
| 300 (kept) | 73.5% | 3.744 |

Updates 100 and 300 tie on completion, and 300 has the higher varied return.

## What to keep in mind

- **The standard rule changed before this run.** The previous run required the
  standard return to stay within 0.01 of SFT-v3, which would have rejected this
  checkpoint. This run judged clear mistakes instead, for the reasons in the main
  README. The change was made before any v5 score existed.
- **Training was unstable.** Validation moved by up to 17 points between checks.
  The cause has not been tested.
- **The final test is now used.** Varied seeds 32000 to 32999 and harder seeds
  100040 to 100079 must not decide another comparison. A next run needs new ones.

## Files

- `final_test.json`: final test scores and intervals
- `validation_summary.json`: every validation check
- `updates.jsonl`: training signal for each of the 300 updates
