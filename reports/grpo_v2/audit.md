# GRPO-v2 Canary Audit

## Decision

Outcome: `matched_baseline`.

Keep `chirag070901/jirarl-qwen3-0.6b-sft-neutral-v2` as the recommended policy.
Do not scale GRPO on the current benchmark.

## Behavioral comparison

| Metric | Neutral-v2 SFT | GRPO-v2 canary | Change |
| :--- | ---: | ---: | ---: |
| Completion rate | `1.0` | `1.0` | `0.0` |
| Mean episode return | `3.773667` | `3.773667` | `0.0` |
| Invalid-action rate | `0.0` | `0.0` | `0.0` |
| Productive-transition rate | `1.0` | `1.0` | `0.0` |
| Mean steps | `8.333333` | `8.333333` | `0.0` |
| Dominant-action rate | `0.44` | `0.44` | `0.0` |
| Same-action repeat rate | `0.181818` | `0.181818` | `0.0` |

Both policies completed 60/60 episodes and produced the same 140 assignments,
140 start-work actions, and 220 resolutions. Every one of the 500 transitions
was productive.

## Training signal

- Optimizer steps: 20
- Candidate generations per group: 4
- Zero-reward-variance groups: 20/20
- Zero-gradient steps: 20/20
- Mean entropy: approximately `0.002359`

GRPO learns by ranking candidates within each group. Because every group had
equal rewards, all relative advantages and policy gradients were zero. The
saved candidate therefore showed no measurable behavioral change from SFT.

The first audit printed `mean_environment_reward: 0.0` because its parser knew
only the v1 reward function name. GRPO-v2 used `balanced_progress_reward`; the
updated analyzer discovers reward names dynamically. This display bug does not
change the zero-variance or zero-gradient conclusion.

## Interpretation

This is not a second SFT failure and not a GRPO improvement. Neutral-v2 SFT
already saturated the in-distribution benchmark, leaving no observable
headroom. A longer run is unjustified until an OOD or failure-state benchmark
produces diverse candidates, different rewards, and non-zero gradients.
