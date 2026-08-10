# Tomorrow: Safe Recovery Checklist

Do not continue from `jirarl-qwen3-0.6b-grpo`. GRPO v1 is an archived negative
result. Tomorrow begins from a new neutral dataset and a fresh SFT adapter.

## 1. Start a clean Colab GPU runtime

Add the existing write-capable `HF_TOKEN` secret and enable notebook access.
Run:

```python
from google.colab import userdata
import os

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

Clone and install the pinned project environment:

```bash
!git clone --depth 1 https://github.com/git-chirag/jira-env-simulation.git /content/jira-env-simulation
%cd /content/jira-env-simulation
!pip install -q -r requirements-training.txt -r requirements.txt
```

If the repository already exists in a still-clean runtime, use `git pull
--ff-only` instead of cloning.

## 2. Generate and upload neutral-v2 data

```bash
!python prepare_training_data.py \
  --output-dir /content/jira-data-neutral-v2 \
  --train-episodes-per-task 100 \
  --validation-episodes-per-task 20 \
  --test-episodes-per-task 20 \
  --observation-mode neutral

!python validate_training_data.py --data-dir /content/jira-data-neutral-v2

!python upload_dataset.py \
  --repo-id chirag070901/jira-agent-trajectories-neutral-v2 \
  --data-dir /content/jira-data-neutral-v2
```

Expected validation facts:

- 3,500 rows
- 420 episodes
- 0 guided-hint rows
- 0 cross-split duplicate rows
- all 420 expert episodes completed

Stop if any expectation fails.

## 3. Train neutral-v2 SFT

```bash
!python -u -m training.sft --config training/sft_neutral_config.json
```

This publishes `chirag070901/jirarl-qwen3-0.6b-sft-neutral-v2`.

## 4. Evaluate neutral-v2 SFT before any GRPO

```bash
!python -u -m training.evaluate_sft_rollouts \
  --config training/sft_neutral_rollout_config.json
```

Run the absolute policy gate:

```bash
!python -m training.check_rollout_gate \
  --rollouts /content/jirarl-sft-neutral-v2-rollouts/rollouts.jsonl
```

The command exits with code `2` if the policy is still collapsed. If it fails,
stop. Inspect the action/effect counts instead of running GRPO.

## 5. Only if SFT passes: run the GRPO-v2 canary

```bash
!python -u -m training.grpo --config training/grpo_v2_canary_config.json
```

Read the final `quality_gate`. It must say `"passed": true`. Otherwise stop.

## 6. Evaluate the 20-step canary

```bash
!python -u -m training.evaluate_sft_rollouts \
  --config training/grpo_v2_rollout_config.json
```

Compare it directly with its SFT starting policy:

```bash
!python -m training.check_improvement_gate \
  --baseline-rollouts /content/jirarl-sft-neutral-v2-rollouts/rollouts.jsonl \
  --candidate-rollouts /content/jirarl-grpo-v2-canary-rollouts/rollouts.jsonl
```

Only a zero exit code permits a longer GRPO run. Do not judge the canary by
training loss.

## 7. Save an auditable comparison

```bash
!python -m training.analyze_rollouts \
  --baseline-rollouts /content/jirarl-sft-neutral-v2-rollouts/rollouts.jsonl \
  --candidate-rollouts /content/jirarl-grpo-v2-canary-rollouts/rollouts.jsonl \
  --trainer-state /content/jirarl-qwen3-0.6b-grpo-v2-canary/trainer_state.json \
  --output-dir /content/grpo-v2-audit
```

Download or upload `/content/grpo-v2-audit/audit.json` and `audit.md` before the
runtime disconnects.

## If there is very little time

Complete steps 1–4 only. A neutral SFT model that passes episode evaluation is
more valuable and defensible than another unvalidated GRPO run.
