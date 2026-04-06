# SmolVLM QLoRA Training Upgrade Design

**Date:** 2026-04-06

## Goal

Upgrade the current QLoRA training scaffold from a synthetic GPT-2 smoke run into a real `SmolVLM-500M-Instruct` training entrypoint for DocVQA, while keeping the repository structure, command surface, and lightweight single-GPU constraints stable.

## Current State

- The baseline inference pipeline already runs end to end with `SmolVLM-500M-Instruct`.
- The repository currently reports a baseline exact-match accuracy of `0.6523` on `DocVQA validation[:256]`.
- The existing training script, `src/training/train_qlora.py`, is only a scaffold:
  - it loads DocVQA samples
  - it builds a tiny GPT-2 language model
  - it applies LoRA to that GPT-2 model
  - it does not train the real SmolVLM vision-language model
- The clean WSL2 experiment environment `smolvlm-docvqa-exp` can now run the scaffold smoke training after installing `peft==0.13.2`.

## Non-Goals

- Full hyperparameter search for the best QLoRA recipe
- Large-scale ablations
- Final long-running training jobs in this step
- Paper polishing beyond updating status references if needed

## Constraints

- Runtime environment remains `WSL2 + Miniconda`.
- Target hardware remains a single `GTX 1080 Ti 11GB`.
- Existing user-facing entrypoints should stay stable:
  - `src/training/train_qlora.py`
  - `scripts/train/run_qlora.sh`
  - `configs/train/qlora.yaml`
- The first milestone is a real `max_steps=1` smoke run, not a final training recipe.

## Recommended Approach

Replace the synthetic GPT-2 training core with a real SmolVLM QLoRA pipeline, but do it as a minimum viable training path:

1. Load `SmolVLM-500M-Instruct` with the Hugging Face processor and vision-to-sequence model class.
2. Format DocVQA examples into the multimodal chat structure expected by SmolVLM.
3. Use the processor to build model inputs from document images and answer supervision text.
4. Apply LoRA through `peft` to the real model modules.
5. Keep the training config intentionally narrow so that one-step smoke validation is cheap and debuggable.

This is the best trade-off for the current phase because it validates the true training path without prematurely optimizing every training detail.

## Alternatives Considered

### Option A: Keep the GPT-2 scaffold and only improve documentation

- Pros:
  - lowest implementation risk
  - no new modeling work
- Cons:
  - does not advance the real experiment
  - leaves the repository unable to train the actual target model

### Option B: Jump straight to a full production-style SmolVLM training stack

- Pros:
  - closer to the final experiment end state
- Cons:
  - harder to debug on the first pass
  - mixes training correctness, optimization, memory tuning, and experiment control into one risky change

### Option C: Build a minimal real SmolVLM smoke path first

- Pros:
  - validates the true model/data path early
  - keeps failures local and diagnosable
  - preserves momentum toward the actual coursework experiment
- Cons:
  - still requires follow-up tuning after the smoke run succeeds

This design chooses Option C.

## Architecture

### Training Entry

`src/training/train_qlora.py` remains the top-level training entry. It should continue to:

- parse CLI overrides
- load YAML config
- resolve output directories safely
- construct the model, processor, dataset pipeline, and trainer

The internal implementation changes from a synthetic language-only scaffold to a real multimodal training path.

### Dataset Formatting

`src/data/docvqa_dataset.py` remains responsible for loading and normalizing DocVQA rows. It should keep returning simple structured examples with:

- `question`
- `answers`
- `image`

If extra helper formatting is needed for training, it should be added as focused helper functions rather than overloading the base loader with training-only behavior.

### Processor and Supervision Path

The new training path should:

- build a user prompt from the DocVQA question
- choose the first available answer as the supervised target for the smoke path
- construct multimodal messages containing the document image and question text
- let the processor tokenize the prompt and image together
- create labels so the model is trained against the answer text while keeping the data path simple enough for early verification

This first version should optimize for correctness and inspectability, not perfect masking sophistication.

### LoRA Attachment

The model should use `peft` LoRA on explicitly configured target modules from the YAML config. The configuration should remain externalized in `configs/train/qlora.yaml` so we can tune targets later without rewriting training code.

### Verification Boundary

There are two verification layers:

- unit tests for config parsing, path handling, and training data preparation helpers
- a fresh WSL2 smoke run using the real SmolVLM model with `max_steps=1`

The smoke run is the acceptance check for this phase.

## Error Handling

The implementation should fail loudly when:

- required optional dependencies for training are missing
- model loading fails
- dataset loading fails without synthetic fallback explicitly enabled
- the config omits required model or LoRA settings

The implementation should not silently fall back to the GPT-2 scaffold anymore.

## Testing Strategy

The test update should focus on stable invariants:

- config parsing still resolves repo-relative defaults correctly
- output directories remain anchored safely
- training example preparation returns the expected fields and answer selection
- helper functions can be tested without requiring a real GPU or downloading the model

The real smoke run should then verify:

- the environment can load the processor and model
- LoRA attachment succeeds
- the trainer starts
- a one-step training run completes without crashing

## Success Criteria

This design is complete when all of the following are true:

- `train_qlora.py` loads the real `SmolVLM-500M-Instruct` path instead of a synthetic GPT-2 scaffold
- the YAML config still drives training behavior
- the repository tests covering the updated helpers pass
- a fresh `max_steps=1` QLoRA smoke run completes in `smolvlm-docvqa-exp`
- the command surface remains stable for later full experiments
