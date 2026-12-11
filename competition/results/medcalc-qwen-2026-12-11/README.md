# Qwen3.5-9B on MedCalc, 2026-12-11

The submission model, run C trained with replay rows, is first. Below it are results on one held-out set. They cover the base model, a model tuned on its own correct replies, called run 1, and a model tuned on the dataset's written explanations, called run C. They also cover run C against two copies of its rows that hold wrong answers. Every number below comes from the saved replies of the evaluation runs; `numbers.json` holds the statistics and `paired_stats.py` recomputes them.

## The submission model

The submission model is run C trained with replay rows. Its training rows are the 2,090 MedCalc rows of run C and 1,500 replay rows, which are the base model's own replies to general, maths and tool-call prompts. Training used seed 42, the same recipe and 2 epochs, and epoch 2 is the model. It was scored once on the pinned notes and once on the fresh notes. No reply was cut at either cap on the pinned notes.

| Model | Pinned 150, 2,048 | Pinned 150, 4,096 | Fresh 150, 2,048 | Fresh 150, 4,096 | Both 300, 2,048 | Both 300, 4,096 |
|---|---|---|---|---|---|---|
| Base | 43.1 | 48.7 | 42.9 | 49.3 | 43.0 | 49.0 |
| Run C without replay rows, training seed 42 | 52.0 | 54.7 | 54.4 | 58.0 | 53.2 | 56.3 |
| Submission model | 51.3 | 53.8 | 52.0 | 56.2 | 51.7 | 55.0 |

Submission model minus base, in points, with the bootstrap 95% interval over notes:

| Notes | Cap | All | Risk | Diagnosis |
|---|---|---|---|---|
| Pinned 150 | 2,048 | +8.2 (0.2 to 16.0) | +9.4 (1.1 to 17.5) | +3.3 (-16.7 to 23.3) |
| Pinned 150 | 4,096 | +5.1 (-3.1 to 13.3) | +7.2 (-1.7 to 16.1) | -3.3 (-23.3 to 16.7) |
| Fresh 150 | 2,048 | +9.1 (1.8 to 16.4) | +9.4 (1.1 to 17.8) | +7.8 (-6.7 to 22.2) |
| Fresh 150 | 4,096 | +6.9 (-0.7 to 14.7) | +8.1 (-0.8 to 16.9) | +2.2 (-10.0 to 15.6) |
| Both 300 | 2,048 | +8.7 (3.3 to 13.9) | +9.4 (3.5 to 15.4) | +5.6 (-7.2 to 17.8) |
| Both 300 | 4,096 | +6.0 (0.6 to 11.4) | +7.6 (1.1 to 13.9) | -0.6 (-12.2 to 11.7) |

Tests on all notes, as p values:

| Notes | Pair test, 2,048 | Note sign test, 2,048 | Pair test, 4,096 | Note sign test, 4,096 |
|---|---|---|---|---|
| pinned 150 | 0.0076 | 0.28 | 0.12 | 0.76 |
| fresh 150 | 0.0021 | 0.0127 | 0.0271 | 0.17 |
| both 300 | below 0.0001 | 0.0095 | 0.0066 | 0.21 |

On the 300 notes the interval at 4,096 tokens starts at 0.6 points above zero, and the note sign test does not reach 0.05 at that cap. At 2,048 both tests and the interval exclude zero. Risk notes carry the gain, and the diagnosis notes are too few to show a difference in either direction.

The submission model minus run C without replay rows is -0.7 at 2,048 (-5.1 to 3.8) and -0.9 at 4,096 (-5.6 to 3.8) on the pinned notes. The replay rows leave the MedCalc accuracy at run C's level, within the 3.4-point spread between run C's two training seeds. The submission model was trained once.

### Gate F for the submission model

The same check as for run C below, on the same items and settings, with the adapter `explain-replay` at epoch 2. No benchmark drops past its allowance.

| Benchmark | Items | Base | Submission model | Drop | Allowed | 95% interval of the drop | Status |
|---|---|---|---|---|---|---|---|
| IFEval | 200 | 81.50 | 79.67 | 1.83 | 5.00 | -0.67 to 4.50 | within allowance |
| GSM8K | 200 | 84.50 | 85.33 | -0.83 | 8.00 | -3.00 to 1.17 | within allowance |
| GPQA Diamond | 198 | 60.61 | 59.26 | 1.35 | 3.02 | -2.53 to 5.22 | within allowance |
| BFCL, simple and multiple | 200 | 91.67 | 92.50 | -0.83 | 3.00 | -1.83 to 0.00 | within allowance |

The upper end of the interval of the drop is inside the allowance for IFEval, GSM8K and BFCL. For GPQA Diamond it is past the allowance (5.22 against 3.02), so 198 items do not exclude a drop of up to about 5 points. Reply lengths match the base model's again. GSM8K replies average 317 to 355 tokens against 317 to 328, and GPQA Diamond replies 2,223 to 2,291 against 2,216 to 2,271. Per seed, 86 to 90 GPQA replies are cut at the cap against 84 to 89 for the base model, and a cut reply counts as wrong for both.

## Gate F result for run C without replay rows

Run C at epoch 2, trained without replay rows, does not pass Gate F. Three of the four general benchmarks fell past their allowance against the base model; only GSM8K held. The check ran both models with thinking off and the MedCalc sampling settings, one user message per item, 3 seeds and a cap of 3,072 new tokens per reply (1,024 for BFCL). The allowed drop is the larger of 3 points and twice the base model's seed spread. The interval is a bootstrap 95% interval of base minus tuned over the items both scored. The record is in the general-skills-qwen-2026-12-11 results folder of the gate-f branch.

| Benchmark | Items | Base | Run C epoch 2 | Drop | Allowed | 95% interval of the drop | Status |
|---|---|---|---|---|---|---|---|
| IFEval | 200 | 81.50 | 74.50 | 7.00 | 5.00 | 3.33 to 10.67 | past allowance |
| GSM8K | 200 | 84.50 | 81.83 | 2.67 | 8.00 | -2.17 to 7.83 | within allowance |
| GPQA Diamond | 198 | 60.61 | 35.02 | 25.59 | 3.02 | 19.19 to 31.82 | past allowance |
| BFCL, simple and multiple | 200 | 91.67 | 80.33 | 11.33 | 3.00 | 7.83 to 15.17 | past allowance |

Run C writes shorter replies than the base model outside MedCalc too. GSM8K replies average 146 to 149 tokens against 317 to 328, and GPQA Diamond replies 675 to 745 against 2,216 to 2,271. On GPQA Diamond 84 to 89 of the base model's 198 replies per seed reach the cap before an answer, so its score is a floor. On BFCL, 79 of run C's 600 replies made no tool call, against 5 of the base model's 600.

## Setup

The evaluation uses 150 test notes of MedCalc-Bench Verified (`test_data.csv`, SHA-256 `9d296b09…`): 10 notes for each of the 15 risk and diagnosis calculators, 120 risk and 30 diagnosis, drawn with seed 20261210. Each note is answered with three sampling seeds, 450 replies per model, with thinking off, temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5 and at most 4,096 new tokens. A reply counts as right at a cap when the grader marks its final answer right and it used no more tokens than the cap.

Both tuned models are LoRA fine-tunes of `Qwen/Qwen3.5-9B` on the attention and MLP projections of the language layers: learning rate 1e-4 with a cosine schedule and 10 warm-up steps, two epochs, packed rows of at most 8,192 tokens, thinking-off chat format. They differ only in the rows.

| Run | Rows | Reply in each row |
|---|---|---|
| Run 1 | 1,275 | The base model's own shortest correct reply to the note, from 4 replies per note; 815 of the 2,090 training notes had no correct finished reply and are left out |
| Run C | 2,090 | The dataset's written explanation, then the answer as JSON |

The 2,090 training notes are the risk and diagnosis rows of the training split after the notes that overlap a test note are removed (`../medcalc-note-overlap-2026-12-10/`).

## Accuracy

Accuracy in percent over the 450 replies of each model, at three caps. The spread is the highest seed minus the lowest, in points.

| Model | 2,048 | 3,072 | 4,096 | Spread at 4,096 | Replies cut off at 4,096 | Right replies, median and 90th percentile tokens |
|---|---|---|---|---|---|---|
| Base | 43.1 | 47.1 | 48.7 | 4.7 | 107 of 450 | 836 and 2,121 |
| Run 1, epoch 1 | 38.7 | 44.0 | 45.8 | 2.0 | 74 | 850 and 2,393 |
| Run 1, epoch 2 | 40.0 | 44.2 | 46.0 | 4.7 | 61 | 817 and 2,367 |
| Run C, epoch 1 | 51.6 | 52.2 | 52.2 | 2.0 | 0 | 630 and 1,289 |
| Run C, epoch 2 | 52.0 | 54.7 | 54.7 | 6.7 | 0 | 644 and 1,336 |

## Paired comparison

Each run answered the same notes with the same three seeds. The table compares run C at epoch 2 with the base model. The interval is a bootstrap 95% interval of the accuracy difference, 10,000 resamples of the notes with each note's three replies kept together. The pair test is McNemar's exact test on the 450 note-by-seed pairs, counting the pairs where only one model is right; the replies of one note are not independent, so it is the optimistic test. The note test is an exact sign test on the 150 notes' mean differences, and it is the conservative one.

| Cap | Notes | Difference, points | 95% interval | Pairs only run C right / only base right | Pair test p | Notes run C better / base better | Note test p |
|---|---|---|---|---|---|---|---|
| 2,048 | all 150 | +8.9 | 1.8 to 16.0 | 100 / 60 | 0.002 | 49 / 30 | 0.042 |
| 2,048 | risk 120 | +10.3 | 2.5 to 17.8 | 82 / 45 | 0.001 | 40 / 22 | 0.030 |
| 2,048 | diagnosis 30 | +3.3 | -13.3 to 20.0 | 18 / 15 | 0.728 | 9 / 8 | 1.000 |
| 4,096 | all 150 | +6.0 | -1.8 to 13.6 | 101 / 74 | 0.049 | 49 / 40 | 0.397 |
| 4,096 | risk 120 | +8.3 | 0.0 to 16.7 | 87 / 57 | 0.015 | 42 / 31 | 0.242 |
| 4,096 | diagnosis 30 | -3.3 | -20.0 to 13.3 | 14 / 17 | 0.720 | 7 / 9 | 0.804 |

Run 1 at epoch 2 against the base model is -2.7 points at 4,096, with an interval of -7.6 to 2.0 and a pair test p of 0.29. At 2,048 it is -3.1 points, interval -7.6 to 1.3, p 0.18. Run C against run 1 at epoch 2 is +8.7 points at 4,096, interval 1.8 to 15.8, pair test p 0.004 and note test p 0.12. At 2,048 it is +12.0 points, interval 5.3 to 18.7.

## Where the gain comes from

The base model's replies run to the limit more often than run C's. Over the 450 pairs at 4,096 tokens:

| Pairs | Count | Base right | Run C right |
|---|---|---|---|
| Base reply ended within the cap | 343 | 217 | 204 |
| Base reply ran to the cap | 107 | 2 | 42 |

Where the base model finished its reply it was right 63.3% of the time and run C 59.5%. The whole gain is in the 107 pairs where the base model was cut off, 42 of which run C answered correctly. Run C's replies are short, a mean of 848 tokens against about 2,020 for the base model, and none of them reached the cap.

## What this supports

- Run 1 does not beat the base model at any cap: the differences are negative and the intervals include zero.
- Run C, training seed 42, beats the base model at a 2,048-token cap on risk and on all notes, by both tests and by the interval, on the pinned notes and on the fresh ones.
- At 4,096 tokens, seed 42 is ahead by 6.0 points on the pinned notes, with an interval from -1.8 to +13.6. On the fresh notes it is ahead by 8.7 (2.0 to 15.6), and on the 300 notes by 7.3 (2.2 to 12.4). Seed 43 alone is ahead by 2.7 on the pinned notes, 5.8 on the fresh notes and 4.2 on the 300, intervals that include zero. With both seeds pooled the advantage is 5.8 points on the 300 notes, interval 0.9 to 10.7 and note sign test p 0.078, and 4.3 on the pinned notes alone, interval -3.0 to 11.7. The advantage at 4,096 is positive in every comparison, and it is above zero by the paired interval for seed 42 on the fresh and 300 notes and for the two seeds pooled on the fresh and 300 notes.
- The 30 diagnosis notes carry no information in either direction.
- Run C's gain on MedCalc comes with a loss on general benchmarks: it fails Gate F on IFEval, GPQA Diamond and BFCL. With replay rows added the MedCalc accuracy stays at run C's level and no benchmark drops past its allowance.
- At 4,096 tokens the gain comes from answers the base model never finished, not from better answers where it did finish.

## Prediction and outcome

Before any model was trained on these rows, `../medcalc-prediction-2026-12-11/` recorded and time-stamped the expectation: models trained on the clean set, the 15% set and the 30% set with one recipe rank clean above wrong15 above wrong30 in accuracy on these 150 notes, and a gap smaller than the spread over sampling seeds counts as no separation. The damaged sets are run C's rows with 15% and 30% of each calculator's answers changed, in the answer JSON and in the last sentence of the explanation, which states it. The recipe is run C's, two epochs, scored at epoch 2.

| Set | 2,048 | Spread | 4,096 | Spread |
|---|---|---|---|---|
| Clean (run C) | 52.0 | 6.7 | 54.7 | 6.7 |
| wrong15 | 46.9 | 1.3 | 49.1 | 0.7 |
| wrong30 | 38.0 | 3.3 | 39.6 | 4.0 |

Accuracy in percent over 450 replies, spread in points. The order is the predicted one at both caps. Each step below is the higher-ranked set minus the lower one, with a bootstrap 95% interval that resamples the 150 notes, each with its three replies, and the share of 10,000 resamples in which the predicted order holds. A step holds by the interval when the whole interval is above zero, and by the prediction's own rule when the difference is larger than the larger of the two sets' spreads.

| Cap | Step | Difference, points | 95% interval | Resamples with the order | Larger spread | Holds by interval | Holds by spread rule |
|---|---|---|---|---|---|---|---|
| 2,048 | Clean over wrong15 | +5.1 | 2.0 to 8.4 | 99.9% | 6.7 | yes | no |
| 2,048 | wrong15 over wrong30 | +8.9 | 4.7 to 13.1 | 100.0% | 3.3 | yes | yes |
| 2,048 | Clean over wrong30 | +14.0 | 9.6 to 18.4 | 100.0% | 6.7 | yes | yes |
| 4,096 | Clean over wrong15 | +5.6 | 2.2 to 8.9 | 100.0% | 6.7 | yes | no |
| 4,096 | wrong15 over wrong30 | +9.6 | 4.9 to 14.2 | 100.0% | 4.0 | yes | yes |
| 4,096 | Clean over wrong30 | +15.1 | 10.2 to 19.8 | 100.0% | 6.7 | yes | yes |

The first step does not meet the prediction's rule: the clean model's three seeds span 6.7 points, wider than the 5.1 and 5.6 point gap to wrong15. The paired interval does separate them, because the same notes are compared. Both measures are reported.

The four calculators that ranked the sets in the prediction have 10 notes each, 30 replies per set, so each step below has a wide interval. "Holds" marks an interval above zero. Differences in points, intervals in brackets.

| Calculator | Cap | Clean | wrong15 | wrong30 | Clean over wrong15 | wrong15 over wrong30 | Clean over wrong30 |
|---|---|---|---|---|---|---|---|
| CHA2DS2-VASc | 2,048 | 36.7 | 26.7 | 30.0 | +10.0 (0.0 to 20.0) | -3.3 (-16.7 to 10.0) | +6.7 (-6.7 to 20.0) |
| CHA2DS2-VASc | 4,096 | 36.7 | 26.7 | 30.0 | +10.0 (3.3 to 20.0) holds | -3.3 (-16.7 to 10.0) | +6.7 (-6.7 to 20.0) |
| HEART score | 2,048 and 4,096 | 16.7 | 20.0 | 10.0 | -3.3 (-13.3 to 6.7) | +10.0 (0.0 to 20.0) | +6.7 (-6.7 to 20.0) |
| SIRS | 2,048 and 4,096 | 96.7 | 83.3 | 63.3 | +13.3 (3.3 to 23.3) holds | +20.0 (3.3 to 36.7) holds | +33.3 (16.7 to 50.0) holds |
| Wells' criteria for pulmonary embolism | 2,048 | 53.3 | 46.7 | 30.0 | +6.7 (-10.0 to 20.0) | +16.7 (6.7 to 26.7) holds | +23.3 (6.7 to 40.0) holds |
| Wells' criteria for pulmonary embolism | 4,096 | 53.3 | 46.7 | 30.0 | +6.7 (-10.0 to 20.0) | +16.7 (6.7 to 26.7) holds | +23.3 (10.0 to 40.0) holds |

What this supports:

- Over all 150 notes the order clean, wrong15, wrong30 holds at both caps, and every step is above zero by the paired interval. The first step is within the seed spread.
- Training does not remove the damage: each extra 15% of wrong answers in the rows costs 5 to 10 points of accuracy, and the 30% set loses 14 to 15 points against clean.
- Per calculator, only SIRS shows the full order. Wells' criteria show the last two steps, CHA2DS2-VASc only the first step at 4,096 and a reversed middle step, and HEART score a reversed first step. With 10 notes each these calculator results do not test the prediction in either direction.
- The damaged sets were trained once each, so the gaps between sets include run-to-run variation of the training; the section below measures it for the clean set.

## Fresh notes and a second training seed

Two checks on the run C result. The fresh notes are the other 10 notes of each of the 15 calculators: 150 test notes that no reported MedCalc score used, listed in a registration written before the run (item seed 20261212, no note in common with the pinned 150). A second training seed, 43, trained run C's rows again. Both training seeds and the base model were scored on the pinned notes and on the fresh notes with the same settings.

| Model | Pinned 150, 2,048 | Pinned 150, 4,096 | Fresh 150, 2,048 | Fresh 150, 4,096 | Both 300, 2,048 | Both 300, 4,096 |
|---|---|---|---|---|---|---|
| Base | 43.1 | 48.7 | 42.9 | 49.3 | 43.0 | 49.0 |
| Run C, training seed 42 | 52.0 | 54.7 | 54.4 | 58.0 | 53.2 | 56.3 |
| Run C, training seed 43 | 48.4 | 51.3 | 51.6 | 55.1 | 50.0 | 53.2 |
| Run C, the two seeds pooled | 50.2 | 53.0 | 53.0 | 56.6 | 51.6 | 54.8 |

Differences from the base model in points, with the bootstrap 95% interval over notes, for all notes, risk notes and diagnosis notes. The pooled rows count each note's six replies, three from each training seed, against the base model's three.

| Comparison | Cap | All | Risk | Diagnosis |
|---|---|---|---|---|
| Seed 42, pinned 150 | 2,048 | +8.9 (1.8 to 16.0) | +10.3 (2.5 to 17.8) | +3.3 (-13.3 to 20.0) |
| Seed 42, pinned 150 | 4,096 | +6.0 (-1.8 to 13.6) | +8.3 (0.0 to 16.7) | -3.3 (-20.0 to 13.3) |
| Seed 42, fresh 150 | 2,048 | +11.6 (4.7 to 18.4) | +13.1 (5.6 to 20.8) | +5.6 (-8.9 to 20.0) |
| Seed 42, fresh 150 | 4,096 | +8.7 (2.0 to 15.6) | +10.8 (2.8 to 18.9) | 0.0 (-13.3 to 13.3) |
| Seed 42, both 300 | 2,048 | +10.2 (5.4 to 15.1) | +11.7 (6.2 to 17.1) | +4.4 (-6.7 to 15.6) |
| Seed 42, both 300 | 4,096 | +7.3 (2.2 to 12.4) | +9.6 (4.0 to 15.4) | -1.7 (-12.2 to 8.9) |
| Seed 43, pinned 150 | 2,048 | +5.3 (-2.0 to 12.7) | +6.9 (-0.8 to 15.0) | -1.1 (-20.0 to 16.7) |
| Seed 43, pinned 150 | 4,096 | +2.7 (-4.9 to 10.2) | +5.3 (-3.1 to 13.6) | -7.8 (-25.6 to 8.9) |
| Seed 43, fresh 150 | 2,048 | +8.7 (2.0 to 15.3) | +7.2 (-0.6 to 15.0) | +14.4 (3.3 to 26.7) |
| Seed 43, fresh 150 | 4,096 | +5.8 (-1.1 to 12.7) | +5.0 (-3.3 to 13.1) | +8.9 (-1.1 to 20.0) |
| Seed 43, both 300 | 2,048 | +7.0 (1.9 to 12.1) | +7.1 (1.5 to 12.8) | +6.7 (-4.4 to 17.8) |
| Seed 43, both 300 | 4,096 | +4.2 (-0.9 to 9.3) | +5.1 (-0.8 to 10.8) | +0.6 (-10.0 to 10.6) |
| Both seeds pooled, pinned 150 | 2,048 | +7.1 (0.1 to 14.0) | +8.6 (1.1 to 16.2) | +1.1 (-16.1 to 18.3) |
| Both seeds pooled, pinned 150 | 4,096 | +4.3 (-3.0 to 11.7) | +6.8 (-1.5 to 15.0) | -5.6 (-21.7 to 10.6) |
| Both seeds pooled, fresh 150 | 2,048 | +10.1 (3.8 to 16.7) | +10.1 (3.1 to 17.5) | +10.0 (-2.8 to 23.3) |
| Both seeds pooled, fresh 150 | 4,096 | +7.2 (0.8 to 13.8) | +7.9 (0.4 to 15.1) | +4.4 (-6.7 to 16.7) |
| Both seeds pooled, both 300 | 2,048 | +8.6 (4.1 to 13.2) | +9.4 (4.0 to 14.6) | +5.6 (-5.6 to 16.4) |
| Both seeds pooled, both 300 | 4,096 | +5.8 (0.9 to 10.7) | +7.4 (1.8 to 13.0) | -0.6 (-10.6 to 9.4) |

On all 300 notes with both seeds pooled, the note sign test gives p 0.0017 at 2,048 and p 0.078 at 4,096.

The two training seeds differ by 3.4 points at 4,096 on the pinned notes (54.7 and 51.3) and by 2.9 on the fresh notes (58.0 and 55.1); seed 42 is the higher on both sets, and the difference on the fresh notes has an interval from -7.6 to 1.8, so the seeds are not separated.

### The first step of the predicted order against the training-seed spread

The first step, clean over wrong15, is the one that missed the prediction's seed-spread rule. At 4,096 wrong15 scores 49.1. The two clean training seeds give:

| Clean set | Accuracy | Gap to wrong15 | 95% interval | Larger than the 3.4-point training-seed spread | Larger than that set's own sampling-seed spread |
|---|---|---|---|---|---|
| Training seed 42 | 54.7 | +5.6 | 2.2 to 8.9 | yes | no, spread 6.7 |
| Training seed 43 | 51.3 | +2.2 | -2.4 to 6.9 | no | no, spread 6.0 |
| The two pooled | 53.0 | +3.9 | 0.4 to 7.4 | yes, by 0.5 | not defined |

Step 1 does not clear the rule. Against the training-seed spread it clears for seed 42 and, by half a point, for the pooled pair, and it does not clear for seed 43. Against the sampling-seed spread, the yardstick the prediction named, it clears for neither training seed. The pooled interval sits above zero by less than a point. At 2,048 the pooled gap is 3.3 points, interval 0.0 to 6.8, below the 3.6-point spread. The wrong15 and wrong30 sets were trained once, so their own training-seed spread is not known; steps 2 and 3, at 9.6 and 15.1 points, are larger than 3.4 anyway. Step 1 is not established at this size; steps 2 and 3 are.

## Limits

Run C was trained with two seeds and every other set once, so run-to-run variation of the training is measured for run C only. Both epochs were scored on the pinned notes, and epoch 2 is the one compared. Both training seeds were scored on the pinned and the fresh notes.

## Sources and rerun

The replies are on the `halo-runs` Modal volume. Base, run 1 epoch 1 and run 1 epoch 2 are under `qwen-medcalc/qwen-20261211T032500Z/clean/eval/`, and run C epochs 1 and 2 under `qwen-medcalc/qwen-20261211T040438Z/explain/eval/`. The damaged sets' epoch 2 are under `qwen-medcalc/qwen-20261211T044146Z/explain-wrong15/eval/epoch2/` and `qwen-medcalc/qwen-20261211T044148Z/explain-wrong30/eval/epoch2/`. The second training seed is under `qwen-medcalc/qwen-20261211T045846Z/explain-seed43/eval/epoch2/`, and the fresh-note replies under `qwen-medcalc-eval/fresh-20261211T044520Z/{base,epoch2}/`. Each folder holds `items.jsonl`, `report.json` and `replies/seed{1,2,3}.jsonl`.

The statistics rerun from this folder:

```bash
PYTHONPATH=../../.. python paired_stats.py --runs <folder with the run folders listed above> --out numbers.json
```

The bootstrap seed is 20261211, so the output repeats exactly. The fresh notes are scored by the folders `fresh-base` and `fresh-runC-epoch2`, and the second training seed by `runC-seed43-epoch2`.
