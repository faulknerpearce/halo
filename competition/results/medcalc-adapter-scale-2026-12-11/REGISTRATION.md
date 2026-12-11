# Scaling the submitted adapter toward base, registered before scoring

Registered on 2026-12-11 before any scaled adapter was scored. Eval only: no training.

## Question

Does a blend of the submitted adapter with the base model, made by scaling the adapter's weight update, score higher on MedCalc than the submitted adapter? The submitted adapter is worse than base on five calculators: CURB-65, the PERC rule, Wells' criteria for pulmonary embolism, the Revised Cardiac Risk Index and SIRS. A smaller update may keep the shorter replies and lose less on them.

## Models

- Submitted adapter: `qwen-medcalc/qwen-20261211T055251Z/explain-replay/train/checkpoint-304` on the `halo-runs` volume, epoch 2 of run C with the replay rows. Weights SHA-256 `4ba52724ec7c7bffe5657627489c5b6a50af328f43ea4b6ac48239146690a412`.
- Two blends, `scale-0.50` and `scale-0.75`, written by `scripts/after_training/scale_lora_adapter.py` through `scripts/training/modal/qwen_adapter_scale.py` to `qwen-adapter-scale/submitted/` on the volume. Each copy multiplies every `lora_B` weight by the factor in fp32 and casts back to bf16; `lora_A`, the config and the tokenizer files are the submitted ones; the config gives rank 16 and alpha 32. The adapter has no DoRA and no `modules_to_save`, so the copy adds exactly the factor times the submitted update to the base weights, up to bf16 rounding of `lora_B`. Each copy's `scale.json` records its weights' SHA-256, and the results README will list both.
- Base Qwen3.5-9B and the submitted adapter are not scored again. Their saved replies are reused: pinned from `qwen-medcalc/qwen-20261211T032500Z/clean/eval/` (base) and `qwen-medcalc/qwen-20261211T055251Z/explain-replay/eval/epoch2/` (submission), fresh from `qwen-medcalc-eval/fresh-20261211T044520Z/base/` and `qwen-medcalc-eval/fresh-replay-20261211T062735Z/`.

## Measurement

The submission's own settings, unchanged: `scripts.environments.inference.medcalc_eval` through `scripts/training/modal/qwen_medcalc_eval.py`, one B200 in `halo:vllm-0.32.0-1.3.0`, thinking off, 3 sampling seeds, temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5, replies cut at 4,096 tokens and read at 2,048, 3,072 and 4,096.

1. Score both blends on the 150 pinned notes (item seed 20261210).
2. A blend beats the submission on pinned when its accuracy over the 450 replies is above the submission's at both 2,048 and 4,096, which are 51.3% and 53.8%. Only then is that blend scored on the 150 fresh notes, with `--fresh --item_seed 20261212`. When both beat it, the one higher at 4,096 is scored; at a tie, the one higher at 2,048.
3. The per-calculator accuracy of each blend at 4,096 is reported beside base and the submission, on the notes each was scored on, with CURB-65, the PERC rule, Wells' PE, RCRI and SIRS first.

## Swap rule

A blend replaces the submitted adapter only when all three hold:

- on the fresh notes at 4,096 its accuracy is at least the submission's 56.2%;
- over all 300 notes at 4,096, the paired bootstrap of blend minus submission has a 95% interval whose lower end is above zero. It resamples notes with their 3 replies, 10,000 times with bootstrap seed 20261211, as [`paired_stats.py`](../medcalc-qwen-2026-12-11/paired_stats.py) does;
- Gate F passes for it: on IFEval, GSM8K, GPQA Diamond and BFCL simple and multiple over 3 seeds, its drop from base is within the allowance, the larger of 3 points and twice base's seed spread, as in [the Gate F results](../general-skills-qwen-2026-12-11/RESULTS.md). Gate F runs only with Austin's go-ahead; without it there is no swap.

Otherwise the submission stays. The result is reported whichever way it falls.

## Budget

$7.60 of the team's $70 is left before this test, and the whole Modal account has spent $163 of its $200. The MedCalc evals have a hard cap of $2.50, and no other paid run is part of this test. Caps at $7.25 per B200-hour:

| Run | Cap | Expected |
|---|---|---|
| Scaling, CPU container | 15 min | under $0.05 |
| Pinned eval of both blends, one container | 12 min, $1.45 | about $0.90 |
| Fresh eval of one blend, one container | 8 min, $0.97 | about $0.45 |
| Gate F of the winning blend, only after the first two swap conditions pass and with Austin's go-ahead | 12 min, $1.45 | about $1.30 |

The MedCalc evals together are capped at $2.42. With Gate F the caps total $3.92, which fits in what is left.
