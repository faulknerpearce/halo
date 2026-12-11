# Gate F for Qwen3.5-9B: run C epoch 2 against base

One B200 container in Halo's vLLM image, 15 minutes for both models, billed $1.85 (cap $2.90). The command is in
the docstring of [`general_skills_eval.py`](../../../scripts/training/modal/general_skills_eval.py). Both models: thinking off, the MedCalc sampling settings
(temperature 1, top-p 0.95, top-k 20, presence penalty 1.5), one user message per item, seeds 1 to 3, a cap of 3,072 new
tokens per reply (1,024 for BFCL). The tuned model is the adapter
`qwen-medcalc/qwen-20261211T040438Z/explain/train/checkpoint-232` (rank 16) on `Qwen/Qwen3.5-9B`.

## Comparison

Score is the mean over 3 seeds in points. The allowed drop is the larger of 3 points and twice base's seed spread. The
interval is the 95% bootstrap interval of base minus tuned over the items both scored.

| Benchmark | Items | Base | Tuned | Drop | Allowed | 95% interval of the drop | Status |
|---|---|---|---|---|---|---|---|
| IFEval | 200 | 81.50 | 74.50 | 7.00 | 5.00 | 3.33 to 10.67 | drop past allowance |
| GSM8K | 200 | 84.50 | 81.83 | 2.67 | 8.00 | -2.17 to 7.83 | within allowance |
| GPQA Diamond | 198 | 60.61 | 35.02 | 25.59 | 3.02 | 19.19 to 31.82 | drop past allowance |
| BFCL simple and multiple | 200 | 91.67 | 80.33 | 11.33 | 3.00 | 7.83 to 15.17 | drop past allowance |

Gate F: a benchmark dropped past its allowance. `gate_f.json` and `gate_f.txt` hold the comparison tool's output.

## Per seed

| Benchmark | Base seeds | Tuned seeds |
|---|---|---|
| IFEval | 81.0, 83.0, 80.5 | 75.5, 76.0, 72.0 |
| GSM8K | 82.5, 86.5, 84.5 | 80.0, 82.5, 83.0 |
| GPQA Diamond | 61.1, 59.6, 61.1 | 39.4, 32.8, 32.8 |
| BFCL | 91.5, 92.0, 91.5 | 80.5, 79.0, 81.5 |

## Reply length and cut replies

Mean tokens per reply and replies cut at the cap, per seed 1, 2, 3.

| Benchmark | Base tokens | Base cut | Tuned tokens | Tuned cut |
|---|---|---|---|---|
| IFEval | 334, 340, 328 | 0, 0, 0 | 338, 330, 301 | 3, 1, 1 |
| GSM8K | 318, 328, 317 | 0, 0, 0 | 146, 149, 149 | 0, 0, 0 |
| GPQA Diamond | 2,271, 2,222, 2,216 | 89, 86, 84 | 723, 745, 675 | 4, 6, 1 |
| BFCL | 53, 53, 54 | 0, 0, 0 | 53, 54, 52 | 0, 0, 0 |

On GPQA Diamond base writes long reasoning and 84 to 89 of its 198 replies per seed reach the cap before an answer, so its
score is a floor; the tuned model's replies are about a third as long. In BFCL 79 of the tuned model's 600 replies made no
tool call, against 5 of base's 600; the other failure reasons match base's. BFCL rows hold the score and the reason, not the
reply text.

## Epoch 1 adapter

The adapter saved after the first epoch of the same run
(`qwen-medcalc/qwen-20261211T040438Z/explain/train/checkpoint-116`, rank 16), scored with the same command, settings and
base report. One B200 container, about 9 minutes, billed $1.10 (cap $1.10). Files: `epoch1/` and
`gate_f_epoch1.json`, `gate_f_epoch1.txt`.

| Benchmark | Base | Epoch 1 | Drop | Allowed | 95% interval of the drop | Status |
|---|---|---|---|---|---|---|
| IFEval | 81.50 | 74.00 | 7.50 | 5.00 | 4.33 to 10.50 | drop past allowance |
| GSM8K | 84.50 | 81.33 | 3.17 | 8.00 | -2.00 to 8.33 | within allowance |
| GPQA Diamond | 60.61 | 35.86 | 24.75 | 3.02 | 18.52 to 30.81 | drop past allowance |
| BFCL simple and multiple | 91.67 | 80.17 | 11.50 | 3.00 | 7.83 to 15.50 | drop past allowance |

Per seed, epoch 1: IFEval 70.0, 77.0, 75.0; GSM8K 79.0, 84.0, 81.0; GPQA 31.8, 38.9, 36.9; BFCL 81.5, 78.5, 80.5. Mean
tokens per reply: IFEval 311 to 343, GSM8K 145 to 150, GPQA 663 to 676 (2 to 3 cut), BFCL 52 to 56.

The epoch-1 drops equal epoch 2's within the interval on every benchmark. In BFCL 80 of the 600 epoch-1 replies made no tool
call (epoch 2: 79, base: 5). Each of those replies answers the question in prose, for example "The factorial of 5 is 120" or
"The final speed of the object after 5 seconds is 49.05 m/s", where the base model calls the function.

## Replay retrain, epoch 2

The adapter `qwen-medcalc/qwen-20261211T055251Z/explain-replay/train/checkpoint-304` (epoch 2 of 2, rank 16), scored with the
same command, settings and base report. One B200 container (06:17 to about 06:27 UTC), billed $1.32 against a cap of
$1.30. Files: `replay/` and `gate_f_replay.json`, `gate_f_replay.txt`.

| Benchmark | Base | Replay | Drop | Allowed | 95% interval of the drop | Status |
|---|---|---|---|---|---|---|
| IFEval | 81.50 | 79.67 | 1.83 | 5.00 | -0.67 to 4.50 | within allowance |
| GSM8K | 84.50 | 85.33 | -0.83 | 8.00 | -3.00 to 1.17 | within allowance |
| GPQA Diamond | 60.61 | 59.26 | 1.35 | 3.02 | -2.53 to 5.22 | within allowance |
| BFCL simple and multiple | 91.67 | 92.50 | -0.83 | 3.00 | -1.83 to 0.00 | within allowance |

Gate F passes: no benchmark drops past its allowance. The upper end of the 95% interval of the drop is inside the allowance
for IFEval, GSM8K and BFCL, and past it for GPQA Diamond (5.22 against 3.02), so a GPQA drop of up to about 5 points is not
excluded by 198 items.

Per seed, replay: IFEval 79.5, 80.5, 79.0; GSM8K 85.5, 85.5, 85.0; GPQA 59.1, 59.6, 59.1; BFCL 92.5, 92.5, 92.5.

Reply lengths match base again. Mean tokens per reply, base against replay: IFEval 328 to 340 against 334 to 363, GSM8K 317 to
328 against 317 to 355, GPQA 2,216 to 2,271 against 2,223 to 2,291, BFCL 53 to 54 against 53. Replies cut at the 3,072-token
GPQA cap: 84 to 89 for base and 86 to 90 for replay (run C epoch 2: 1 to 6, with 663 to 745 mean tokens). Every reply cut at a
cap is scored as wrong for both models, so the GPQA scores of base and replay carry the same cost of the cap.
