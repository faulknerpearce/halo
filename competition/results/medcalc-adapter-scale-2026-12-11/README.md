# Results of scaling the submitted adapter toward base

Registered in [REGISTRATION.md](REGISTRATION.md) before scoring. Neither blend beats the submission on the pinned notes, so under the registered rule the fresh notes were not scored and the submitted adapter stays.

## Blends

| Blend | Weights SHA-256 | lora_B tensors scaled |
|---|---|---|
| `scale-0.50` | `9c94158c1f866e8ad5aa0275879b5de53cdda2510c2f9ed043582078cc2bc866` | 128 |
| `scale-0.75` | `3ece319396d44c95c726dc24b78325c9b0e2b21b3f190b610c301fd50cdfec46` | 128 |

Both come from the submitted adapter, weights SHA-256 `4ba52724ec7c7bffe5657627489c5b6a50af328f43ea4b6ac48239146690a412`. Each folder's `scale.json` is the record the scaling tool wrote.

## Pinned notes

150 notes, item seed 20261210, 3 seeds, thinking off, one B200 container on `aseryx-halo` (18:16 to 18:25 UTC). Accuracy over the 450 replies, in percent. Base and the submission are their saved replies, graded the same way.

| Cap | Base | Submission | Scale 0.75 | Scale 0.50 | Registered bar |
|---|---|---|---|---|---|
| 2,048 | 43.1 | 51.3 | 49.6 | 45.6 | above 51.3 |
| 3,072 | 47.1 | 53.8 | 50.9 | 46.4 | |
| 4,096 | 48.7 | 53.8 | 50.9 | 46.7 | above 53.8 |

Blend minus submission, paired over notes, 10,000 resamples, bootstrap seed 20261211:

| Blend | Cap | Difference | 95% interval |
|---|---|---|---|
| Scale 0.75 | 2,048 | -1.8 | -8.0 to +4.4 |
| Scale 0.75 | 4,096 | -2.9 | -9.3 to +3.3 |
| Scale 0.50 | 2,048 | -5.8 | -12.9 to +1.1 |
| Scale 0.50 | 4,096 | -7.1 | -14.4 to 0.0 |

Mean reply length in tokens: base 2,017, submission 847, scale 0.75 815, scale 0.50 859. Replies that reached the 4,096 cap: base 107, submission 0, scale 0.75 0, scale 0.50 15.

## Per calculator at 4,096

Pinned notes, 10 notes and 30 replies per calculator, accuracy in percent. The five calculators where the submission is below base come first.

| Calculator | Base | Submission | Scale 0.75 | Scale 0.50 |
|---|---|---|---|---|
| CURB-65 Score for Pneumonia Severity | 93.3 | 53.3 | 66.7 | 86.7 |
| PERC Rule for Pulmonary Embolism | 100.0 | 53.3 | 76.7 | 76.7 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 83.3 | 76.7 | 76.7 | 70.0 |
| SIRS Criteria | 90.0 | 86.7 | 100.0 | 90.0 |
| Wells' Criteria for Pulmonary Embolism | 66.7 | 46.7 | 63.3 | 63.3 |
| APACHE II Score | 0.0 | 36.7 | 23.3 | 0.0 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 63.3 | 50.0 | 70.0 | 70.0 |
| Caprini Score for Venous Thromboembolism (2005) | 6.7 | 43.3 | 13.3 | 3.3 |
| Charlson Comorbidity Index (CCI) | 13.3 | 40.0 | 36.7 | 33.3 |
| FeverPAIN Score for Strep Pharyngitis | 36.7 | 76.7 | 30.0 | 60.0 |
| Glasgow-Blatchford Bleeding Score (GBS) | 46.7 | 70.0 | 46.7 | 16.7 |
| HAS-BLED Score for Major Bleeding Risk | 50.0 | 70.0 | 30.0 | 30.0 |
| HEART Score for Major Cardiac Events | 26.7 | 20.0 | 30.0 | 36.7 |
| Sequential Organ Failure Assessment (SOFA) Score | 6.7 | 16.7 | 23.3 | 23.3 |
| Wells' Criteria for DVT | 46.7 | 66.7 | 76.7 | 40.0 |

Scaling back recovers part of the loss on CURB-65, the PERC rule and Wells' criteria for pulmonary embolism, and at 0.75 on SIRS, but it gives back more on APACHE II, Caprini, FeverPAIN, the Glasgow-Blatchford score and HAS-BLED, where the full update gains most over base.

## Files

- `scale050/`, `scale075/`: `report.json`, `items.jsonl`, the replies per seed and `scale.json`.

The numbers above were graded with `load_run` and `build_outcomes` from [`paired_stats.py`](../medcalc-qwen-2026-12-11/paired_stats.py); base and submission replies are on the `halo-runs` volume in the folders the registration names.

## Cost

Scaling on CPU $0.0003, eval dry run $0.0005, pinned eval of both blends $1.14 (Modal billing report). The fresh eval and Gate F did not run.
