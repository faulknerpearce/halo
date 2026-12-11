# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-9B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @faulknerpearce
- Branch of the public fork that holds the final code: submission/public

## What changed and why

Qwen3.5-9B, thinking off, is fine-tuned with a rank-16 LoRA (Halo's `scripts/training/sft.py`, the recipe `examples/sft/qwen3_5/qwen3.5-9b-medcalc-nothink-lora.yaml`) on 3,590 rows. 2,090 rows are MedCalc-Bench Verified training notes of the risk and diagnosis calculators whose reply is the dataset's worked explanation and the answer JSON; 1,500 rows are the base model's own replies to oasst2, GSM8K and function-calling prompts that share no text with the general benchmarks, which keep its general behaviour. The rows are built by `scripts/before_training/medcalc` and `scripts/before_training/replay`; the eval is `scripts.environments.inference.medcalc_eval`.

## Result

Accuracy on 150 held-out MedCalc-Bench Verified risk and diagnosis notes, fraction right: 0.487 for base Qwen3.5-9B, 0.538 with the adapter, mean of 3 sampling seeds, thinking off, temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5, replies cut at 4,096 tokens, one B200; training seed 42.

- 150 further notes outside the pinned draw, cap 2048: 0.429 to 0.520; cap 4096: 0.493 to 0.562.
- Gate F, base to adapter: IFEval 81.50 to 79.67 (allowed drop 5.0), GSM8K 84.50 to 85.33 (8.0), GPQA Diamond 60.61 to 59.26 (3.02), BFCL simple and multiple 91.67 to 92.50 (3.0).

## How to reproduce

```bash
python scripts/training/sft.py examples/sft/qwen3_5/qwen3.5-9b-medcalc-nothink-lora.yaml --report_to=none
```

One GPU, measured on a B200, about 13 minutes. The recipe loads its 3,590 training rows from the dataset repository named in `finetune.dataset`, a placeholder name until the rows are published.

The eval command scores a model, the adapter or the base model, over 3 seeds:

```bash
python -m scripts.environments.inference.medcalc_eval --model <model> --out_dir <out_dir> --caps 2048 3072 4096
```

## What it builds on

Qwen/Qwen3.5-9B, nsk7153/MedCalc-Bench-Verified, OpenAssistant/oasst2 (Apache-2.0), openai/gsm8k (MIT) and NousResearch/hermes-function-calling-v1 (Apache-2.0).

## Limits

The gain is measured on held-out notes of one public set. On the further notes the 95% interval of the difference over items is -0.007 to +0.147 (bootstrap seed 20261211), and the adapter was trained under one seed. On GPQA Diamond the 95% interval of the drop reaches 5.2 points, past its 3.0 allowance, so a drop of that size is not excluded by 198 items. It was not run on a laptop. Scaling the adapter's update back toward the base model, by 0.75 or 0.50, did not beat it on the pinned notes ([results](results/medcalc-adapter-scale-2026-12-11/README.md)).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @faulknerpearce, 2026-12-01
- Rules read and accepted by: @Taladhak, 2026-12-01
