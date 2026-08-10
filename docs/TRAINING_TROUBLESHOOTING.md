# Training Troubleshooting, Results, and Follow-up Work

This document records the failures encountered while training the Jira agent,
why they happened, how they were fixed, and what should be improved after the
first complete GRPO experiment. It is intended to make the Colab workflow
reproducible without relying on the original development conversation.

For the complete final diagnosis and recovery design, see
[PROJECT_HANDOFF.md](PROJECT_HANDOFF.md). For exact next commands, see
[TOMORROW_CHECKLIST.md](TOMORROW_CHECKLIST.md).

## Current Training Flow

1. Generate deterministic expert Jira trajectories from the environment.
2. Upload the train, validation, and untouched test splits to Hugging Face.
3. Train a 4-bit QLoRA adapter with supervised fine-tuning (SFT).
4. Evaluate one-step structured actions and complete neutral environment rollouts.
5. Start GRPO from the SFT adapter and score sampled actions in the real environment.
6. Compare the SFT and GRPO policies on the same held-out neutral episode seeds.

No paid LLM API is required. Colab supplies the GPU, Hugging Face stores the
dataset and LoRA adapters, and `JiraTaskEnvironment` supplies executable rewards.

## SFT Results and Their Meaning

The completed SFT run used 2,500 training examples, 500 validation examples,
and reserved 500 test examples. Its final reported values included:

| Metric | Value | Interpretation |
| :--- | ---: | :--- |
| Training loss | `0.3469` | Token-level supervised objective on expert completions |
| Validation loss | `0.2516` | Token-level objective on the validation split |
| Mean token accuracy | `0.9217` | Roughly 92% of evaluated completion tokens matched |

Mean token accuracy is not model task accuracy and does not mean the model
passed 92% of Jira episodes. Operational quality must be measured by valid
actions, episode completion, return, and steps in the environment.

The initial one-step evaluator reported an implausible 100% exact-match result
for the SFT adapter. This was treated as a diagnostic warning rather than a
resume claim. The complete neutral rollout was the more meaningful benchmark:

- completion rate: `0.0`
- mean episode return: `0.334333`
- invalid-action rate: `0.0`
- mean steps: `11.0`

This shows that SFT learned the JSON/action schema but did not learn enough
state-dependent workflow strategy. That gap is the motivation for GRPO.

## Failures Encountered and Fixes

### Hugging Face authentication returned HTTP 401

**Cause:** Colab could read the `HF_TOKEN` secret, but its value was invalid,
revoked, copied incorrectly, or notebook access was disabled.

**Fix:** Create a new write-capable Hugging Face token, store only the token
value in the Colab secret named `HF_TOKEN`, enable notebook access, and verify it
with `whoami()` before starting a long job. Never commit the token to Git.

### Colab repository pull or clone failed

**Cause:** A previous clone already existed, or Colab/Gemini had modified the
working copy and `git pull --ff-only` could not fast-forward it. Saving a Colab
notebook to GitHub is a separate action from editing the temporary clone under
`/content`.

**Fix:** Treat `/content/jira-env-simulation` as an ephemeral runtime checkout.
Pull only into a clean checkout. If a runtime checkout is disposable and has
diverged, reconnect with a fresh runtime and reopen the checked-in notebook.

### The notebook showed only `CalledProcessError`

**Cause:** Running training through `subprocess.run(..., check=True)` surfaced
only the child process exit code in the notebook cell.

**Fix:** Run the module unbuffered with `python -u` while debugging. This keeps
the real traceback and live progress visible in Colab.

### SFT failed while unscaling BF16 gradients

**Error:** `_amp_foreach_non_finite_check_and_unscale_cuda` was not implemented
for `BFloat16`.

**Cause:** Qwen/PEFT could attach LoRA parameters in BF16 while the Trainer used
FP16 GradScaler. That GPU/runtime combination cannot use the FP16 scaler to
unscale BF16 gradients.

**Fix:** Use FP16 as the 4-bit compute dtype and convert all trainable LoRA
parameters to FP32 after the trainer has been constructed. The frozen base model
remains quantized, so this does not turn the whole model into FP32.

### Evaluation could not import `policies`

**Cause:** The script was executed by file path, so Python used `training/` as
the import root instead of the repository root.

**Fix:** Run training utilities as modules from the repository root, for example
`python -m training.evaluate_sft`. The scripts also add the project root to the
module search path for direct execution compatibility.

### TRL could not import `weave` and then `mergekit`

**Cause:** TRL 0.26.2 checks optional integrations through package metadata.
The Colab image exposed incomplete optional-package metadata, causing shared
callbacks to import packages that this project never uses.

**Fix:** Before importing `GRPOTrainer`, `training/grpo.py` marks the unused
Weave and MergeKit integrations unavailable. Installing those packages is not
required for Jira GRPO and introduced unrelated dependency conflicts.

### `GRPOConfig` rejected `overwrite_output_dir`

**Cause:** The training requirements allowed Transformers 5.x, whose
`TrainingArguments` API had drifted from the API expected by the pinned TRL
release.

**Fix:** Remove the obsolete argument and constrain future training installs to
`transformers>=4.56.1,<5` and `huggingface_hub>=0.34.0,<1`.

### PEFT model did not expose `warnings_issued`

**Cause:** TRL 0.26.2 directly writes to a warning registry that is not exposed
by some newer Transformers/PEFT model wrappers.

**Fix:** Add the empty registry to the wrapped model before constructing
`GRPOTrainer`. It only suppresses a FLOP-estimation warning and does not affect
model behavior.

### GRPO failed while unscaling BF16 gradients

**Cause:** Checking the adapter before trainer construction was insufficient;
trainer initialization could alter or wrap trainable parameters. FP16 AMP then
encountered a BF16 gradient.

**Fix:** Re-apply the FP32 adapter conversion after `GRPOTrainer` construction
and disable Trainer AMP for GRPO. The frozen base remains 4-bit with FP16
BitsAndBytes compute, while the small trainable adapter remains FP32. This is
slightly slower but reliable across common Colab GPU types.

### Deprecated prompt-length and TensorFlow messages

**Cause:** `max_prompt_length` is deprecated in TRL 0.26.2, and the unused
TensorBoard reporting integration imported TensorFlow.

**Fix:** Filter tokenized prompt rows before building the dataset, remove the
deprecated trainer argument, and use normal console/JSON metrics instead of the
unused TensorBoard callback.

## Verified GRPO Smoke Test

The five-step, no-upload smoke test completed successfully with:

```json
{
  "prompt_states": 500,
  "num_generations": 4,
  "max_steps": 5,
  "reward_functions": {
    "environment": 1.0,
    "schema": 0.1
  },
  "train_runtime": 27.3265,
  "train_steps_per_second": 0.183,
  "train_loss": 0.0
}
```

This verifies model loading, neutral prompt construction, four-way sampling,
environment reward execution, backward passes, optimizer steps, and final
adapter saving. It does not establish policy improvement.

A displayed GRPO loss of `0.0` is not automatically a failure. GRPO centers
advantages within each group, so the reported scalar loss can be near zero even
when individual samples produce policy gradients. During the full experiment,
inspect reward spread, reward standard deviation, gradient norm, completion
samples, and held-out rollout results. If rewards and gradient norms are always
zero, the four generations are too similar or receive identical rewards and the
run has no useful learning signal.

## Final GRPO v1 Result

The 100-step run completed, but the held-out policy regressed:

- completion rate remained `0.0`
- mean episode return fell from SFT `0.334333` to GRPO `0.154`
- GRPO emitted `resolve_ticket` on all 660 evaluation steps
- only 3/660 transitions actually resolved a ticket
- 78/100 training steps had zero reward variance and zero gradient norm

GRPO v1 is preserved as an auditable negative result. It must not be used as the
starting point for future training. The checked-in neutral-v2 workflow starts
again from base Qwen and a fresh hint-free SFT adapter.

## Reproducing and Resuming the Archived v1 Experiment

The commands in this section are historical and must not be used as the next
recovery run. Use [TOMORROW_CHECKLIST.md](TOMORROW_CHECKLIST.md) for neutral-v2.

The completed 100-step v1 configuration was run with:

```bash
python -u -m training.grpo --config training/grpo_config.json
```

After training, run the prepared held-out evaluation configuration:

```bash
python -u -m training.evaluate_sft_rollouts --config training/grpo_rollout_config.json
```

It uses the same test seeds, episode count, observation mode, and deterministic
generation settings as the SFT neutral baseline, then uploads both the summary
and raw trajectories to the GRPO adapter repository.

After a Colab interruption, reconnect to a GPU runtime, authenticate, pull the
latest source, and resume the latest Hub checkpoint:

```bash
python -u -m training.grpo --config training/grpo_config.json --resume-from-hub
```

## Prioritized Follow-up Work

### Required after the first full run

1. Evaluate the GRPO adapter on exactly the same untouched neutral seeds used
   for the SFT rollout baseline.
2. Report completion rate, mean episode return, invalid-action rate, mean steps,
   and per-difficulty results for both policies side by side.
3. Save raw prompts, all four sampled actions, component rewards, and resulting
   transitions so the claimed improvement is auditable.
4. Plot environment reward, schema reward, reward standard deviation, gradient
   norm, completion length, and KL-related metrics across optimizer steps.
5. Verify that checkpoints and the final adapter can be loaded in a fresh
   runtime and reproduce the reported evaluation.

### Improve experiment quality

1. Run at least three GRPO seeds and report mean and variation instead of one
   lucky run.
2. Add semantic train/test de-duplication and more varied wording, ticket IDs,
   dependency graphs, and queue sizes to reduce template memorization.
3. Add adversarial and out-of-distribution Jira scenarios that were never used
   to generate SFT demonstrations.
4. Add an automatic warning or early stop when every generation in repeated
   groups receives the same reward.
5. Compare GRPO against the SFT, rule-based, and random policies using identical
   episode budgets.
6. Tune temperature, number of generations, reward weights, learning rate, and
   KL coefficient only on validation seeds; keep test seeds untouched.

### Improve engineering quality

1. Produce an exact Colab lock file or container image, including CUDA/PyTorch
   versions, instead of relying only on version ranges.
2. Replace private TRL compatibility flags when upgrading to a release that
   fixes the optional callback imports.
3. Add one GPU integration test that constructs `GRPOTrainer` and performs a
   single optimizer step before starting a long experiment.
4. Add checkpoint corruption/recovery tests and a short model-loading test from
   the public Hugging Face repositories.
5. Finish the architecture explanation and interview-preparation documents,
   including honest discussion of the suspicious one-step SFT evaluation and
   the neutral rollout that corrected it.
