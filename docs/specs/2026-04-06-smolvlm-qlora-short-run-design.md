# SmolVLM QLoRA Short-Run Experiment Design

**Date:** 2026-04-06

## Goal

Run the first real short-duration QLoRA experiment for `SmolVLM-500M-Instruct` on DocVQA in a way that is stable on a single `GTX 1080 Ti`, without disturbing the already-verified smoke configuration.

## Current Context

- The repository now has a real SmolVLM QLoRA training path instead of the earlier synthetic GPT-2 scaffold.
- A one-step smoke run already succeeds in `WSL2 + Miniconda` with the `smolvlm-docvqa-exp` environment.
- The current zero-shot baseline is `0.6523` exact-match accuracy on `DocVQA validation[:256]`.
- The next risk is no longer "can the code start," but "can a slightly longer real training run stay stable and produce a usable checkpoint for follow-up evaluation."

## Non-Goals

- Full-length final training for the paper
- Hyperparameter sweep
- Extensive ablation study
- Immediate pursuit of the best possible validation score

## Why a Short Run First

The training path was only just upgraded from a scaffold to the real SmolVLM stack. Jumping directly into a long run would mix together too many unknowns:

- GPU memory behavior on `GTX 1080 Ti`
- checkpoint writing behavior
- training stability across more than one step
- whether the resulting checkpoint can later be evaluated cleanly

A short real run isolates these risks with much lower cost. If it fails, the failure is still cheap to inspect. If it succeeds, the repository gains a trustworthy starting point for the first longer experiment.

## Recommended Approach

Use a dedicated "formal short run" configuration rather than overwriting the smoke config.

This short-run config should:

- keep `per_device_train_batch_size=1`
- keep the same real SmolVLM + LoRA training path
- increase `max_steps` from smoke scale to a modest stability check
- write outputs into a distinct experiment directory
- remain small enough to stop quickly if the 1080 Ti shows instability

The first short run should target `100` steps, not `300+`, because:

- it is long enough to catch obvious stability and checkpoint issues
- it is still cheap enough to rerun after a config adjustment
- it avoids turning the first formal experiment into an overnight run before the path is fully characterized

## Alternatives Considered

### Option A: Keep using the smoke config and just override CLI flags

- Pros:
  - fastest to start
  - no extra config file
- Cons:
  - easy to lose track of what counts as "smoke" versus "formal short run"
  - weaker experiment traceability

### Option B: Create a separate short-run config

- Pros:
  - cleaner experiment bookkeeping
  - avoids accidental overwrite of the verified smoke recipe
  - makes later comparison against longer runs much easier
- Cons:
  - one extra config file to maintain

### Option C: Skip short run and jump directly to a longer run

- Pros:
  - reaches model-quality results faster if everything works
- Cons:
  - much riskier on the first real training attempt
  - slower debugging if something breaks late

This design chooses Option B.

## Proposed Experiment Layout

### Config Separation

Keep the current `configs/train/qlora.yaml` as the verified smoke configuration.

Add a second formal short-run config, for example:

- `configs/train/qlora_short_run.yaml`

This config should differ mainly in:

- `training.output_dir`
- `training.max_steps`
- any conservative checkpoint cadence needed for inspection

### Output Isolation

Formal short-run artifacts should go to a dedicated directory such as:

- `outputs/checkpoints/qlora_short_run/`

This prevents mixing:

- smoke checkpoints
- future longer-run checkpoints
- baseline outputs

### Verification Flow

The short run should be considered valid only if all of the following hold:

1. the run starts with the real SmolVLM training path
2. it completes the planned step budget without crashing
3. it writes its checkpoint/output directory as configured
4. the repository's core tests still pass after the config and helper changes

### Follow-Up Decision Point

After the `100-step` run, the next action should be decided from evidence:

- if runtime and memory are stable, promote to a longer run such as `300` steps
- if there are numerical warnings or unstable loss behavior, adjust the training recipe before scaling up

## Scope of the Next Implementation

The next implementation cycle should cover only the minimum needed to launch the first formal short run cleanly:

- add the short-run config
- make sure the train wrapper can consume it cleanly
- document the command for the short run
- verify the run in `WSL2 + smolvlm-docvqa-exp`

It should not yet add:

- evaluation of LoRA checkpoints against the full validation split
- advanced training instrumentation
- broad refactoring of the training code

## Success Criteria

This design is complete when all of the following are true:

- the repo contains a dedicated formal short-run config separate from smoke
- the first real short run can be launched from the existing WSL2 environment
- the run completes `100` steps without crashing
- the resulting outputs are isolated from smoke artifacts
- the next scaling decision can be made from observed evidence rather than guesswork
