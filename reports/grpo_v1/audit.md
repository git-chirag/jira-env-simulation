# GRPO v1 Behavioral Audit

## Outcome

| Metric | SFT baseline | GRPO v1 |
| :--- | ---: | ---: |
| Completion rate | 0.000 | 0.000 |
| Mean episode return | 0.334 | 0.154 |
| Productive transition rate | 0.064 | 0.005 |
| Dominant action rate | 0.723 | 1.000 |
| Same-action repeat rate | 0.953 | 1.000 |

## Collapse signature

- SFT dominant action: `assign_ticket` (72.3%).
- GRPO dominant action: `resolve_ticket` (100.0%).
- GRPO effects: `{"resolve_blocked_by_dependency": 7, "resolve_failed_not_in_progress": 56, "resolve_failed_unassigned": 594, "ticket_resolved": 3}`.
- Zero-reward-variance training steps: 78/100 (78.0%).
- Zero-gradient training steps: 78/100 (78.0%).
- Mean completion length fell from 17.54 to 14.00 tokens.

## Decision

GRPO v1 failed its quality gate. Preserve it as an auditable negative result; do not continue training from this adapter.
