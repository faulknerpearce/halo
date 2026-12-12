# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-9B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius
- Team lead: @faulknerpearce
- Branch of the public fork that holds the final code: submission/public

## What changed and why

Qwen3.5-9B, thinking off, is fine-tuned with a rank-16 LoRA (Halo's `scripts/training/sft.py`, the recipe `examples/sft/qwen3_5/qwen3.5-9b-medcalc-nothink-lora.yaml`) on 5,055 rows. 3,555 rows are MedCalc-Bench Verified training notes of the risk and diagnosis calculators. 1,500 rows are the base model's own replies to oasst2, GSM8K and function-calling prompts that share no text with the general benchmarks, which keep its general behaviour. Of the MedCalc rows, 1,969 are replies of DeepSeek-V4.1-Flash (thinking off, served by Nebius Token Factory) with a right answer. 1,354 are such replies written with the reference answer and explanation in the prompt, with APACHE II and the Glasgow-Blatchford score answered table first. 232 are the dataset's worked explanations. The LoRA covers 200 attention, Gated DeltaNet and MLP matrices, 40.1M weights. The rows are built by `scripts/before_training/medcalc` and `scripts/before_training/replay`; the eval is `scripts.environments.inference.medcalc_eval`.

## Result

Accuracy on 150 held-out MedCalc-Bench Verified risk and diagnosis notes, fraction right: 0.487 for base Qwen3.5-9B, 0.618 with the adapter, mean of 3 sampling seeds, thinking off, temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5, replies cut at 4,096 tokens, one B200; training seed 42.

- 150 further notes outside the pinned draw, cap 2048: 0.431 to 0.659; cap 4096: 0.498 to 0.660.
- Gate F, base to adapter: IFEval 82.00 to 79.33 (allowed drop 5.0), GSM8K 84.33 to 83.33 (5.0), GPQA Diamond 61.28 to 67.17 (3.0), BFCL simple and multiple 91.67 to 91.67 (3.0).

## How to reproduce

```bash
python scripts/training/sft.py examples/sft/qwen3_5/qwen3.5-9b-medcalc-nothink-lora.yaml --report_to=none
```

One GPU, measured on a B200, about 18 minutes. The recipe loads its 5,055 training rows from the dataset repository named in `finetune.dataset`.

The eval command scores a model, the adapter or the base model, over 3 seeds:

```bash
python -m scripts.environments.inference.medcalc_eval --model <model> --out_dir <out_dir> --caps 2048 3072 4096
```

## What it builds on

Qwen/Qwen3.5-9B, nsk7153/MedCalc-Bench-Verified, deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT), OpenAssistant/oasst2 (Apache-2.0), openai/gsm8k (MIT) and NousResearch/hermes-function-calling-v1 (Apache-2.0).

## Limits

The gain is measured on held-out notes of one public set. The final rows were designed after the previous candidate's result on the further notes, so those scores are not a test on unseen data. A second training seed (0.611 on the pinned notes at 4,096 tokens) and the general benchmarks do not use them. On the further notes the 95% interval of the gain over the base model is +11.0 to +21.7 points at 4,096 tokens (bootstrap seed 0). The largest gap below the first submission is SIRS, 10.0 points. The 60 diagnosis notes are too few to show a gain. By their point values none of the four general benchmarks drops past its allowance; the 95% interval of the IFEval drop, 0.17 to 5.17 points against an allowance of 5.0, does not rule out a drop past it. It was not run on a laptop.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @faulknerpearce, 2026-12-01
- Rules read and accepted by: @Taladhak, 2026-12-01
