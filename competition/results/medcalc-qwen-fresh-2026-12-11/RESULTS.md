# MedCalc fresh-item eval: results

Run as registered in [REGISTRATION.md](REGISTRATION.md): base Qwen3.5-9B and run C's epoch-2 adapter (rank 16) on the 150
held-out notes that no reported MedCalc score used, 3 sampling seeds, thinking off, 4,096-token cap. One B200 container,
8 minutes, billed $0.88. Each model's `report.json` and per-seed replies are in `base/` and `epoch2/`. A second training seed of run C is in
`seed43/` (see the last section).

## Accuracy

Mean over the 3 seeds, with the per-seed values (accuracy at the cap shown).

| Cap | Base | Run C epoch 2 |
|---|---|---|
| 2,048 | 0.429 (spread 0.040) | 0.544 (spread 0.053) |
| 3,072 | 0.471 (spread 0.027) | 0.580 (spread 0.060) |
| 4,096 | 0.493 (0.480, 0.520, 0.480; spread 0.040) | 0.580 (0.560, 0.560, 0.620; spread 0.060) |

- Replies cut at the 4,096 cap: base 35, 34 and 34 of 150 per seed; run C 0, 0 and 0.
- Tokens of the right replies: base median 832, p90 2,359; run C median 648, p90 1,336.
- On the pinned 150 notes (Blue's reports, same settings): base 0.487, run C epoch 2 0.547 at the 4,096 cap.

## Paired comparison at 4,096

- 450 (item, seed) pairs: run C right and base wrong in 100, base right and run C wrong in 61. McNemar exact two-sided
  p = 0.0026. The three seeds of one item are not independent, so the item-level interval below is the one to read.
- Per-item mean over seeds, difference run C minus base: +0.087 (+8.7 points), 95% bootstrap interval over the 150 items
  (10,000 resamples, seed 0) +0.018 to +0.156.

## By calculator at 4,096

10 notes each, mean over 3 seeds.

| Calculator | Base | Run C |
|---|---|---|
| APACHE II | 0.03 | 0.53 |
| CHA2DS2-VASc | 0.63 | 0.73 |
| CURB-65 | 1.00 | 0.73 |
| Caprini | 0.03 | 0.27 |
| Charlson Comorbidity Index | 0.37 | 0.47 |
| FeverPAIN | 0.20 | 0.43 |
| Glasgow-Blatchford | 0.20 | 0.70 |
| HAS-BLED | 0.37 | 0.57 |
| HEART | 0.27 | 0.30 |
| PERC | 0.93 | 0.77 |
| Revised Cardiac Risk Index | 0.90 | 0.77 |
| SIRS | 0.97 | 0.90 |
| SOFA | 0.23 | 0.20 |
| Wells' DVT | 0.53 | 0.87 |
| Wells' PE | 0.73 | 0.47 |

Run C scores below base on five calculators (CURB-65, PERC, Revised Cardiac Risk Index, SIRS, Wells' PE) and above it on
eight; HEART and SOFA are within 0.03 of base.

## Second training seed (seed 43)

The same recipe and rows trained under seed 43, its epoch-2 adapter
(`qwen-medcalc/qwen-20261211T045846Z/explain-seed43/train/checkpoint-232`, rank 16), scored on the same 150 notes with the
same settings and the same three sampling seeds. One B200 container, billed $0.69. Files: `seed43/report.json` and
`seed43/replies/`.

| Cap | Base | Run C epoch 2, training seed 42 | Run C epoch 2, training seed 43 |
|---|---|---|---|
| 2,048 | 0.429 | 0.544 | 0.516 |
| 3,072 | 0.471 | 0.580 | 0.551 |
| 4,096 | 0.493 | 0.580 (0.560, 0.560, 0.620) | 0.551 (0.527, 0.540, 0.587) |

- Replies cut at the cap: 0 in every seed. Right replies: median 643 tokens, p90 1,341.
- Seed 43 minus base at 4,096: +0.058; 95% bootstrap interval over the 150 items -0.011 to +0.129; McNemar exact p = 0.053
  on 450 pairs (97 pairs right only for seed 43, 71 right only for base).
- Seed 43 minus seed 42 at 4,096: -0.029; 95% interval -0.076 to +0.018; McNemar exact p = 0.19 (36 against 49). The two
  training seeds are not separated on these items.

## Replay retrain, epoch 2

The replay run (SFT on the 2,090 MedCalc explanation rows plus 1,500 replay rows of the base model's own thinking-off
replies; `qwen-medcalc/qwen-20261211T055251Z/explain-replay/train/checkpoint-304`, epoch 2 of 2, 304 of 304 steps, rank 16)
on the same 150 notes with the same settings and sampling seeds. One B200 container, billed $0.42. Files: `replay/report.json`
and `replay/replies/`.

| Cap | Base | Run C seed 42 | Run C seed 43 | Replay |
|---|---|---|---|---|
| 2,048 | 0.429 | 0.544 | 0.516 | 0.520 |
| 3,072 | 0.471 | 0.580 | 0.551 | 0.562 |
| 4,096 | 0.493 | 0.580 | 0.551 | 0.562 (0.540, 0.567, 0.580) |

- Replies cut at the cap: 0 in every seed. Right replies: median 644 tokens, p90 1,582.
- Replay minus base at 4,096: +0.069; 95% bootstrap interval over the 150 items -0.011 to +0.147; McNemar exact p = 0.027 on
  450 pairs (108 right only for replay, 77 right only for base).
- Replay minus run C seed 42: -0.018, interval -0.067 to +0.031, p = 0.47 (42 against 50). Replay minus run C seed 43:
  +0.011, interval -0.033 to +0.056, p = 0.66 (43 against 38). Replay is not separated from either run C seed on MedCalc.
