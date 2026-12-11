# MedCalc fresh-item eval: registration

Written before the run. The eval scores base Qwen3.5-9B and run C's epoch-2 adapter on the 150 held-out notes that no
reported MedCalc score has used, so the gain is read on items the earlier evals never drew.

## Items

- Source: `nsk7153/MedCalc-Bench-Verified`, `test_data.csv` (sha256 `9d296b09668d945d7c4ad8136032e984a3a3b8b0a7b046eb0f9f787331d9d97d`).
- The 15 risk and diagnosis calculators have exactly 20 test notes each. The pinned eval draws 10 of each (item seed
  20261210, 150 items). `--fresh` takes the other 10 of each calculator, so the set is the 150 notes outside the pinned
  draw, whatever the item seed; the seed only orders them. Item seed 20261212 is used.
- `item-ids.txt` lists the 150 ids, sorted. SHA-256 of that list (ids joined by newlines, no trailing newline):
  `2a2f0bc7b7325bd91caa0243e4dba8c0f562ae18987209036ba82c4a79f95546`.
- The ids are disjoint from the pinned 150 (checked on the two items files).
- Training rows were filtered against all 1,100 test notes (no row opens like a test note), so none of the 150 is a
  training note.

## Models and settings

- Base: `Qwen/Qwen3.5-9B`.
- Run C epoch 2: adapter `qwen-medcalc/qwen-20261211T040438Z/explain/train/checkpoint-232` on the `halo-runs` volume (rank 16).
- Thinking off, 3 sampling seeds (1 2 3), reply cap 4,096 tokens; accuracy reported at caps 2,048, 3,072 and 4,096.
- Sampling: temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5; the same settings as every earlier Qwen MedCalc eval.
- Grading: `medcalc_grade` against each note's gold limits, as in the pinned eval.

## Command

```
modal run scripts/training/modal/qwen_medcalc_eval.py --name fresh --out-dir runs/fresh --fresh --item-seed 20261212 \
    --models "epoch2=volume:qwen-medcalc/qwen-20261211T040438Z/explain/train/checkpoint-232 base=Qwen/Qwen3.5-9B" --minutes 20
```

Cap: 20 minutes on one B200, $2.42 at $7.25 per hour.

## Read

- The headline is accuracy at the 4,096 cap, mean over the 3 seeds, with the per-seed spread, for each model.
- The result is compared with the same two models' scores on the pinned 150 (base 0.487, run C epoch 2 0.547 at 4,096).
