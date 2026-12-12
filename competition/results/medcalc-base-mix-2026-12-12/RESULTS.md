# Results of the MedCalc candidates

Results of the candidates registered in [REGISTRATION.md](REGISTRATION.md), read from the saved replies. Pinned means the 150 notes of
item seed 20261210, fresh the 150 notes outside that draw, item seed 20261212. Both use sampling seeds 1, 2 and 3 unless a section says otherwise (the held-out runs of addendum A10 use 4, 5 and 6), thinking off,
and the reply caps of 2,048, 3,072 and 4,096 tokens. "Submission" is the first submission, the replay run on the fork, 3,590 rows, checkpoint-304. A calculator cell is the
mean over its 10 notes, 30 replies. Candidate G passes every swap rule and is the entry: Austin approved the swap, the Hub holds G's adapter (revision `fc38e31b`) and rows (revision `94fad317`). Bootstrap intervals are over notes, 10,000 resamples. The pinned-note intervals of G and of its second seed and the gain table use `compare` of `paired_stats.py` at seed 0. The fresh-note intervals of G use resampling with `random.choices` at seed 0, so one comparison can differ by a tenth of a point between the two. The label-damage test uses `compare` at seed 20261211.

## Candidates

| Candidate | Rows | Adapter | Training | Cost (Modal) |
|---|---|---|---|---|
| A | The submission's 3,590 rows plus 1,005 base-mix replies, 4,595 rows | original | 920.7 s | $3.02 |
| B | The replay rows and MedCalc replies from DeepSeek-V4.1-Flash-1017, thinking off (A4), 4,482 rows | original | 770.9 s | $2.63 |
| C | B's rows | wide (adds the Gated DeltaNet projections) | 979 s | $3.12 |
| D | B's rows plus gated hint rows, addenda A5 to A8, 4,979 rows | wide | 819.6 s, 1.20 times the submitted run's 685.5 s | $2.50 with the pinned eval, $0.42 for the fresh eval, $0.62 for the fresh eval with seeds 4 to 6 |
| E | D's rows with every APACHE II note back on the submission's dataset explanation, addendum A10, 4,952 rows | wide | 831.6 s, 1.21 times | $2.69 with the pinned eval, $1.41 for the fresh eval with seeds 4 to 6 (E, submission and base in one run) |
| F | E's rows with the 74 APACHE II notes on table-first hint rows, addenda A11 and A12, 5,024 rows | wide | 839.9 s, 1.23 times | $2.81 with the pinned eval, $0.67 for the fresh eval with six seeds, $1.24 for Gate F run on F alone |
| G | F's rows with the 78 GBS notes on table-first hint rows, addendum A13, 5,055 rows | wide | 1,058 s, 1.54 times | $3.17 with the pinned eval, $0.55 for the fresh eval with six seeds, $0.94 for Gate F run on G alone, $3.04 for the seed 43 run with its pinned eval |

## Pinned, 4,096 tokens (per calculator), and the totals

| Calculator | Base | Submission | A | B | C | D |
|---|---|---|---|---|---|---|
| APACHE II Score | 0.00 | 0.37 | 0.33 | 0.10 | 0.30 | 0.00 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 0.63 | 0.50 | 0.60 | 0.63 | 0.60 | 0.60 |
| CURB-65 Score for Pneumonia Severity | 0.93 | 0.53 | 0.77 | 0.87 | 0.93 | 0.93 |
| Caprini Score for Venous Thromboembolism (2005) | 0.07 | 0.43 | 0.27 | 0.07 | 0.30 | 0.53 |
| Charlson Comorbidity Index (CCI) | 0.13 | 0.40 | 0.43 | 0.23 | 0.20 | 0.37 |
| FeverPAIN Score for Strep Pharyngitis | 0.37 | 0.77 | 0.37 | 0.37 | 0.43 | 0.43 |
| Glasgow-Blatchford Bleeding Score (GBS) | 0.47 | 0.70 | 0.80 | 0.50 | 0.43 | 0.60 |
| HAS-BLED Score for Major Bleeding Risk | 0.50 | 0.70 | 0.60 | 0.73 | 0.80 | 0.67 |
| HEART Score for Major Cardiac Events | 0.27 | 0.20 | 0.20 | 0.30 | 0.30 | 0.30 |
| PERC Rule for Pulmonary Embolism | 1.00 | 0.53 | 0.70 | 0.57 | 0.67 | 0.63 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 0.83 | 0.77 | 0.77 | 0.83 | 0.77 | 0.87 |
| SIRS Criteria | 0.90 | 0.87 | 0.93 | 0.93 | 1.00 | 0.97 |
| Sequential Organ Failure Assessment (SOFA) Score | 0.07 | 0.17 | 0.20 | 0.40 | 0.30 | 0.23 |
| Wells' Criteria for DVT | 0.47 | 0.67 | 0.60 | 0.83 | 0.63 | 0.87 |
| Wells' Criteria for Pulmonary Embolism | 0.67 | 0.47 | 0.47 | 0.70 | 0.77 | 0.73 |
| All 15 (4,096) | 0.487 | 0.538 | 0.536 | 0.538 | 0.562 | 0.582 |
| All 15 (2,048) | 0.431 | 0.513 | 0.493 | 0.533 | 0.549 | 0.582 |

Paired with the submission, the mean over the 150 notes of the per-note difference in points, with its standard error (se):

| Pair | 4,096 | 2,048 |
|---|---|---|
| A minus Submission | -0.2 (se 2.5) | -2.0 (se 2.4) |
| B minus Submission | -0.0 (se 3.4) | +2.0 (se 3.2) |
| C minus Submission | +2.4 (se 3.4) | +3.6 (se 3.3) |
| D minus Submission | +4.4 (se 3.3) | +6.9 (se 3.1) |
| D minus C | +2.0 (se 2.7) | +3.3 (se 2.6) |

Only D beats the submission by more than its standard error at both caps. No pinned difference is separable at 4,096: z is 1.3 for D against the submission and 0.7 for D against C.

## Reply style on the pinned replies

Dataset-style replies open with the dataset's template ("listed below", "shown below", "The patient's"), base-style replies with "To calculate", and Flash-style replies with the teacher's step-by-step opening. The last column is the median reply length in words.

| Model | Flash-style | Dataset-style | Base-style | Median words |
|---|---|---|---|---|
| Base | 0.0% | 0.0% | 100.0% | 794 |
| Submission | 0.0% | 100.0% | 0.0% | 428 |
| A | 0.0% | 76.9% | 23.1% | 458 |
| B | 78.2% | 21.8% | 0.0% | 248 |
| C | 78.2% | 21.8% | 0.0% | 241 |
| D | 92.9% | 7.1% | 0.0% | 214 |
| E | 91.6% | 8.4% | 0.0% | 206 |

Accuracy by opening in D's replies: Flash-style 60.8% of 418, dataset-style 25.0% of 32. B's Flash-style replies were right 59.4% of the time and its dataset-style replies 33.7%.

## Candidate D

### Hint rows

For a note whose teacher replies all failed, D replaces the dataset explanation with a reply the teacher wrote with the gold answer and explanation in its prompt (addendum A5). A reply is kept only if it passes the gate of A5 and A6:

- it gives the right answer;
- it contains no self-correction and no mention of the reference;
- it opens with "Let's go through the <calculator> criteria step by step.";
- its word count lies between the p5 and p95 of the calculator's own teacher rows.

- Probe 1, 20 notes: 0 of 20 replies passed, because the prompt asked for an opening the gate refused and the global length range rejected Caprini. Addendum A6 changed the prompt and made the range per calculator.
- Probe 2, 20 notes: 14 of 20 passed, and HEART passed 0 of 2.
- Full run: 883 notes with 2 samples each, then a retry of the 246 notes with no passing reply with 2 more samples each (addenda A7 and A8). Of the 2,258 replies, 1,183 were kept, 738 had a wrong answer, 270 were outside the length range, 39 mentioned the reference, 27 corrected themselves and 1 was unfinished.
- Coverage: 637 of 883 notes before the retry and 676, or 76.6%, after it. There are 1,145 hint rows on 648 notes and 235 notes keep the dataset explanation. The set has 4,979 rows and 2,929,820 MedCalc words, 1.074 times B's.
- Pass rate per calculator, after the retry: GBS 100%, CCI 97.1%, Caprini 87.3%, CHA2DS2-VASc 76.8%, PERC 74.3%, SOFA 61.5%, APACHE II 51.8%, Wells' PE 49.2%, Wells' DVT 43.8%, SIRS 38.1%, HAS-BLED 30.8%, CURB-65 25.0%, FeverPAIN 15.8%, HEART 6.3%, RCRI 0%. A calculator under 30%, which is CURB-65, FeverPAIN, HEART and RCRI, keeps its dataset rows (A7).
- 100 of HEART's 196 replies had the right answer and fewer words than the 175-word floor, and the registered floor was kept. No sum check on the stated total was added, because 7 of 1,147 kept replies disagreed with their own parts.
- Nebius Token Factory cost: about $1.40 for the full run and $0.41 for the retry, as logged in the spend ledger.

### Fresh notes, D against the submission

The submission's fresh replies are those of the replay run in `medcalc-qwen-fresh-2026-12-11/replay`. Mean per calculator at 4,096 tokens over 10 notes and 3 seeds:

| Calculator | Base | Submission | D | D minus submission (points) |
|---|---|---|---|---|
| APACHE II Score | 0.03 | 0.63 | 0.10 | -53.3 |
| Glasgow-Blatchford Bleeding Score (GBS) | 0.20 | 0.70 | 0.50 | -20.0 |
| HEART Score for Major Cardiac Events | 0.27 | 0.37 | 0.33 | -3.3 |
| SIRS Criteria | 0.97 | 0.93 | 0.90 | -3.3 |
| Caprini Score for Venous Thromboembolism (2005) | 0.03 | 0.33 | 0.33 | +0.0 |
| Charlson Comorbidity Index (CCI) | 0.37 | 0.40 | 0.40 | +0.0 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 0.63 | 0.77 | 0.80 | +3.3 |
| Sequential Organ Failure Assessment (SOFA) Score | 0.23 | 0.17 | 0.20 | +3.3 |
| Wells' Criteria for DVT | 0.53 | 0.67 | 0.77 | +10.0 |
| PERC Rule for Pulmonary Embolism | 0.93 | 0.80 | 0.93 | +13.3 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 0.90 | 0.70 | 0.83 | +13.3 |
| FeverPAIN Score for Strep Pharyngitis | 0.20 | 0.43 | 0.67 | +23.3 |
| CURB-65 Score for Pneumonia Severity | 1.00 | 0.63 | 0.97 | +33.3 |
| HAS-BLED Score for Major Bleeding Risk | 0.37 | 0.53 | 0.90 | +36.7 |
| Wells' Criteria for Pulmonary Embolism | 0.73 | 0.37 | 0.77 | +40.0 |
| All 15 (4,096) | 0.493 | 0.562 | 0.627 | |
| All 15 (2,048) | 0.429 | 0.520 | 0.627 | |

| Fresh notes | D | Submission | D minus submission, paired |
|---|---|---|---|
| 4,096 tokens | 0.627 (seeds 0.647, 0.627, 0.607) | 0.562 (0.540, 0.567, 0.580) | +6.4 points, standard error 3.5, item bootstrap interval -0.4 to +13.3 |
| 2,048 tokens | 0.627 | 0.520 | +10.7 points, interval +4.7 to +16.9 |

Per item, at 4,096 tokens D is better on 50 items and the submission on 35 (sign test p 0.128). In the item and seed pairs 98 are right only for D and 69 only for the submission (McNemar exact p 0.030). At 2,048 tokens the items are 53 against 27 (p 0.005) and the pairs 100 against 52 (p 0.0001). No reply was cut at the cap, and D opens Flash-style in 95.1% of its fresh replies.

### Verdict on D

D is not eligible and is not swapped in. It fails two registered rules:

- The style bar of A5, at least 95% Flash-style openings on its pinned replies. D has 92.9%, 418 of 450. Most of the 32 dataset-style replies come from calculators whose rows stayed dataset explanations: HEART 17 of 30, PERC 5 and FeverPAIN 4.
- The collapse rule, which allows no calculator on the fresh notes to be more than 20 points below the submission's. APACHE II is 53.3 points below, 0.10 against 0.63, and GBS is exactly 20.0 below. On the pinned notes APACHE II was 0 of 30, against 0.37 for the submission and 0.30 for C.

D's APACHE II replies are short first-pass tallies, with a median of 302 words on the pinned notes against 1,272 for the submission. The submission's long worked replies score 0.63 on the fresh notes. The seed 43 run was not made for D. Gate F was made later, on Austin's approval, and passes (next section).

### Gate F for D

D (checkpoint-374) and the base model in one run, thinking off, seeds 1 to 3, the settings of the submission's Gate F. The allowed drop is the larger of 3 points and twice the base model's seed spread.

| Benchmark | Base | D | Drop (points) | Allowed | 95% interval of the drop |
|---|---|---|---|---|---|
| IFEval | 82.00 | 80.67 | 1.33 | 5.00 | -0.83 to 3.83 |
| GSM8K | 84.33 | 83.17 | 1.17 | 5.00 | -1.17 to 3.67 |
| GPQA Diamond | 61.28 | 66.50 | -5.22 | 3.00 | -9.60 to -0.84 |
| BFCL | 91.67 | 91.83 | -0.17 | 3.00 | -1.17 to 0.83 |

No benchmark drops past its allowance, so D passes Gate F. D's other results are unchanged: it fails the style bar of A5 and the collapse rule on the fresh notes.

## Fresh notes with sampling seeds 4 to 6

Addendum A10 sets the held-out run for E: the same 150 fresh notes with new sampling seeds, so the notes are not unseen, and E, the submission and the base are scored in one run. D was run again on the same seeds in a separate run, which also tests whether its 0.627 on seeds 1 to 3 was sampling luck. Mean at 4,096 tokens over 10 notes and 3 seeds per calculator:

| Calculator | Base | Submission | D | E | D minus submission (points) | E minus submission (points) |
|---|---|---|---|---|---|---|
| APACHE II Score | 0.03 | 0.53 | 0.07 | 0.13 | -46.7 | -40.0 |
| Glasgow-Blatchford Bleeding Score (GBS) | 0.23 | 0.63 | 0.40 | 0.30 | -23.3 | -33.3 |
| SIRS Criteria | 0.87 | 0.97 | 0.77 | 0.80 | -20.0 | -16.7 |
| HEART Score for Major Cardiac Events | 0.23 | 0.40 | 0.23 | 0.27 | -16.7 | -13.3 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 0.63 | 0.80 | 0.67 | 0.60 | -13.3 | -20.0 |
| Caprini Score for Venous Thromboembolism (2005) | 0.10 | 0.47 | 0.40 | 0.33 | -6.7 | -13.3 |
| Charlson Comorbidity Index (CCI) | 0.40 | 0.40 | 0.33 | 0.23 | -6.7 | -16.7 |
| FeverPAIN Score for Strep Pharyngitis | 0.23 | 0.47 | 0.40 | 0.37 | -6.7 | -10.0 |
| Sequential Organ Failure Assessment (SOFA) Score | 0.30 | 0.30 | 0.40 | 0.27 | +10.0 | -3.3 |
| PERC Rule for Pulmonary Embolism | 1.00 | 0.80 | 0.97 | 0.87 | +16.7 | +6.7 |
| Wells' Criteria for DVT | 0.40 | 0.73 | 0.90 | 0.80 | +16.7 | +6.7 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 0.80 | 0.67 | 0.87 | 0.87 | +20.0 | +20.0 |
| CURB-65 Score for Pneumonia Severity | 0.93 | 0.67 | 0.90 | 0.90 | +23.3 | +23.3 |
| HAS-BLED Score for Major Bleeding Risk | 0.57 | 0.53 | 0.80 | 0.63 | +26.7 | +10.0 |
| Wells' Criteria for Pulmonary Embolism | 0.80 | 0.20 | 0.77 | 0.70 | +56.7 | +50.0 |
| All 15 (4,096) | 0.502 | 0.571 | 0.591 | 0.538 | | |
| All 15 (2,048) | 0.433 | 0.536 | 0.591 | 0.531 | | |

The submission and E come from one run. D comes from a second run with the same seeds, so its paired difference to the submission compares two runs.

| Seeds 4 to 6 | Difference, paired | Item bootstrap interval | Pairs right only for the candidate and only for the submission |
|---|---|---|---|
| E minus submission, 4,096 | -3.3 points, standard error 3.9 | -10.9 to +4.2 | 83 and 98 (McNemar exact p 0.30) |
| E minus submission, 2,048 | -0.4 points, standard error 3.7 | -7.6 to +6.7 | 83 and 85 (p 0.94) |
| D minus submission, 4,096 | +2.0 points, standard error 3.8 | -5.3 to +9.3 | 90 and 81 (p 0.54) |
| D minus submission, 2,048 | +5.6 points, standard error 3.5 | -1.1 to +12.2 | 91 and 66 (p 0.055) |
| D minus base, 4,096 | +8.9 points, standard error 3.1 | +3.1 to +14.7 | |

The seeds move the totals a good deal. The submission scored 0.562 on seeds 1 to 3 and 0.571 on seeds 4 to 6, so its figure is steady. D scored 0.627 on seeds 1 to 3 and 0.591 on seeds 4 to 6. Pooled over the six seeds on the fresh notes:

| Six seeds, fresh notes | D | Submission | D minus submission, paired |
|---|---|---|---|
| 4,096 tokens | 0.609 | 0.567 | +4.2 points, standard error 3.1 |
| 2,048 tokens | 0.609 | 0.528 | +8.1 points, standard error 2.8 |

Pooled over the six seeds, the calculators where D falls more than 20 points below the submission are APACHE II (0.08 against 0.58, -50.0) and GBS (0.45 against 0.67, -21.7).

## Candidate E

E is D's rows with the 74 APACHE II notes returned to the submission's dataset explanations. The row build gives 4,952 rows, 27 fewer than D, and every other row is the same as D's. The overlap check on its rows (Green) found no train and eval note overlap and no 13-word sequence shared by a teacher or hint reply and an eval note.

### Pinned notes

Mean per calculator at 4,096 tokens over 10 notes and 3 seeds. The adapter is checkpoint-378, epoch 2, seed 42.

| Calculator | Submission | D | E | E minus submission (points) | E minus D (points) |
|---|---|---|---|---|---|
| APACHE II Score | 0.37 | 0.00 | 0.10 | -26.7 | +10.0 |
| FeverPAIN Score for Strep Pharyngitis | 0.77 | 0.43 | 0.57 | -20.0 | +13.3 |
| Glasgow-Blatchford Bleeding Score (GBS) | 0.70 | 0.60 | 0.53 | -16.7 | -6.7 |
| Charlson Comorbidity Index (CCI) | 0.40 | 0.37 | 0.40 | +0.0 | +3.3 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 0.50 | 0.60 | 0.53 | +3.3 | -6.7 |
| Caprini Score for Venous Thromboembolism (2005) | 0.43 | 0.53 | 0.47 | +3.3 | -6.7 |
| HAS-BLED Score for Major Bleeding Risk | 0.70 | 0.67 | 0.73 | +3.3 | +6.7 |
| HEART Score for Major Cardiac Events | 0.20 | 0.30 | 0.23 | +3.3 | -6.7 |
| Wells' Criteria for DVT | 0.67 | 0.87 | 0.73 | +6.7 | -13.3 |
| Sequential Organ Failure Assessment (SOFA) Score | 0.17 | 0.23 | 0.27 | +10.0 | +3.3 |
| Wells' Criteria for Pulmonary Embolism | 0.47 | 0.73 | 0.57 | +10.0 | -16.7 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 0.77 | 0.87 | 0.90 | +13.3 | +3.3 |
| SIRS Criteria | 0.87 | 0.97 | 1.00 | +13.3 | +3.3 |
| PERC Rule for Pulmonary Embolism | 0.53 | 0.63 | 0.87 | +33.3 | +23.3 |
| CURB-65 Score for Pneumonia Severity | 0.53 | 0.93 | 0.90 | +36.7 | -3.3 |
| All 15 (4,096) | 0.538 | 0.582 | 0.587 | | |
| All 15 (2,048) | 0.513 | 0.582 | 0.580 | | |

- E at 4,096 tokens scores 0.587, with seeds 0.560, 0.567 and 0.633 and no reply cut off at the cap. Against the submission the paired difference is +4.9 points (standard error 3.4) at 4,096 and +6.7 points (standard error 3.2) at 2,048.
- E minus D is +0.4 points (standard error 2.4) at 4,096, no difference. E minus the base is +10.0 points (standard error 3.0).
- APACHE II did not recover. E scores 0.10 against the submission's 0.37, although all 74 APACHE II notes train on the long dataset explanation. 26 of its 30 APACHE II replies open Flash-style and the median is 443 words against 1,272 for the submission. The model takes one style across the calculators, and the 14 others dominate it.
- Pooled over calculators, PERC, CURB-65, Wells PE, CHA2DS2-VASc, HEART, RCRI and SIRS go from 0.552 for the submission to 0.714 for E, and the other eight from 0.525 to 0.475 (D 0.462).

### Style bar

A10 sets the bar on the 14 calculators other than APACHE II: at least 95% Flash-style openings over their 420 pinned replies.

| Model | Flash-style, 420 pinned replies | Bar |
|---|---|---|
| D | 388, 92.4% | not met |
| E | 386, 91.9% | not met |

E's 34 other openings are dataset-style. HEART has 18 of 30, PERC 5, FeverPAIN 3, CURB-65 2, SIRS 2, the two Wells calculators 2, SOFA 1 and RCRI 1: the calculators whose rows stay dataset explanations (A7 withholds HEART, FeverPAIN, CURB-65 and RCRI) and PERC.

### Fresh notes

The held-out run is in the section above. E scores 0.538 at 4,096 tokens and 0.531 at 2,048, against 0.571 and 0.536 for the submission in the same run. Both bars of A10 fail:

- E does not beat the submission at either cap (-3.3 and -0.4 points).
- Three calculators are 20 or more points below the submission in the same run: APACHE II (0.13 against 0.53, -40.0), GBS (0.30 against 0.63, -33.3) and CHA2DS2-VASc (0.60 against 0.80, -20.0, on the line).

### Verdict on E

E is not eligible and is not swapped in. It fails the style bar on the pinned replies and both fresh bars of A10. Gate F and the seed 43 run were not made for E.

## Candidate F

F is E's rows with the 74 APACHE II notes on hint rows from the same teacher, written with a prompt that opens "Let's go through the APACHE II Score criteria step by step.", writes out the 14 criteria with all their point bands and then takes the note criterion by criterion with a running total (A11, A12). The second probe passed 20 of 20 replies. The full run of 296 replies, 4 for each of the 74 notes, passed 286, or 96.6%. The 10 that failed hold 7 wrong answers, 2 self-corrections and 1 mention of the reference.

72 of the 74 notes have a passing reply, all with at least 2; the other 2, medcalc-train-10508 and medcalc-train-10533, keep the dataset explanation. The passing replies are 665 to 1,090 words, median 848. The row build gives 5,024 rows with the sha256 `4cf673ca4d9d5493646b248fd4a83dbd0a9d2ff8bf596662f835912c7174845d`. 144 of them are APACHE II hint rows, median 824 words. The overlap check (Green) found no match of any kind, and no 13-word sequence shared by one of the 144 replies and an eval note.

Training ran 839.9 s to checkpoint-390, epoch 2, seed 42.

### Pinned notes

Mean per calculator at 4,096 tokens over 10 notes and 3 seeds.

| Calculator | Submission | D | E | F | F minus submission (points) |
|---|---|---|---|---|---|
| FeverPAIN Score for Strep Pharyngitis | 0.77 | 0.43 | 0.57 | 0.33 | -43.3 |
| Glasgow-Blatchford Bleeding Score (GBS) | 0.70 | 0.60 | 0.53 | 0.57 | -13.3 |
| HAS-BLED Score for Major Bleeding Risk | 0.70 | 0.67 | 0.73 | 0.63 | -6.7 |
| HEART Score for Major Cardiac Events | 0.20 | 0.30 | 0.23 | 0.13 | -6.7 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 0.50 | 0.60 | 0.53 | 0.60 | +10.0 |
| Charlson Comorbidity Index (CCI) | 0.40 | 0.37 | 0.40 | 0.50 | +10.0 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 0.77 | 0.87 | 0.90 | 0.87 | +10.0 |
| SIRS Criteria | 0.87 | 0.97 | 1.00 | 0.97 | +10.0 |
| Sequential Organ Failure Assessment (SOFA) Score | 0.17 | 0.23 | 0.27 | 0.33 | +16.7 |
| Caprini Score for Venous Thromboembolism (2005) | 0.43 | 0.53 | 0.47 | 0.63 | +20.0 |
| Wells' Criteria for Pulmonary Embolism | 0.47 | 0.73 | 0.57 | 0.67 | +20.0 |
| APACHE II Score | 0.37 | 0.00 | 0.10 | 0.60 | +23.3 |
| PERC Rule for Pulmonary Embolism | 0.53 | 0.63 | 0.87 | 0.77 | +23.3 |
| Wells' Criteria for DVT | 0.67 | 0.87 | 0.73 | 0.93 | +26.7 |
| CURB-65 Score for Pneumonia Severity | 0.53 | 0.93 | 0.90 | 0.97 | +43.3 |
| All 15 (4,096) | 0.538 | 0.582 | 0.587 | 0.633 | +9.6 |
| All 15 (2,048) | 0.513 | 0.582 | 0.580 | 0.633 | +12.0 |

- F scores 0.633 at 2,048, 3,072 and 4,096 tokens, with seeds 0.620, 0.607 and 0.673 and no reply cut off. The pinned bar (above 0.538) holds.
- Paired against the submission at 4,096 tokens, F is ahead by 9.6 points, standard error 3.5, item bootstrap +2.7 to +16.4. F is better on 57 notes and the submission on 32. Of the note-seed pairs 103 favour F and 60 the submission, McNemar exact p 0.0009.
  At 2,048 tokens the lead is 12.0 points, standard error 3.6, bootstrap +5.3 to +19.1, with 111 pairs against 57.
- F minus the base is +14.7 points, standard error 3.5, at 4,096 tokens and +20.2 at 2,048. F minus D is +5.1, standard error 2.4, and F minus E +4.7, standard error 2.8, at 4,096.
- APACHE II: 18 of 30 correct, all 30 replies Flash-style with a median of 796 words. The stop rule (below 0.30) does not apply.
- Flash-style openings: 389 of the 420 replies to the 14 other calculators, 92.6%, and 419 of all 450. Of the 31 dataset-style openings, 16 are HEART. A11 dropped the style bar; the share is reported.

### Fresh notes, six sampling seeds

F was run on the fresh notes with seeds 1 to 6 in one run. The submission and the base are the pooled runs of seeds 1 to 3 and 4 to 6 of A10. Means over 10 notes and 6 seeds, 4,096 tokens.

| Calculator | Base | Submission | F | F minus submission (points) |
|---|---|---|---|---|
| Glasgow-Blatchford Bleeding Score (GBS) | 21.7 | 66.7 | 35.0 | -31.7 |
| APACHE II Score | 3.3 | 58.3 | 48.3 | -10.0 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 63.3 | 78.3 | 70.0 | -8.3 |
| HEART Score for Major Cardiac Events | 25.0 | 38.3 | 31.7 | -6.7 |
| Charlson Comorbidity Index (CCI) | 38.3 | 40.0 | 35.0 | -5.0 |
| SIRS Criteria | 91.7 | 95.0 | 91.7 | -3.3 |
| Sequential Organ Failure Assessment (SOFA) Score | 26.7 | 23.3 | 31.7 | +8.3 |
| Caprini Score for Venous Thromboembolism (2005) | 6.7 | 40.0 | 48.3 | +8.3 |
| PERC Rule for Pulmonary Embolism | 96.7 | 80.0 | 93.3 | +13.3 |
| Wells' Criteria for DVT | 46.7 | 70.0 | 85.0 | +15.0 |
| FeverPAIN Score for Strep Pharyngitis | 21.7 | 45.0 | 61.7 | +16.7 |
| HAS-BLED Score for Major Bleeding Risk | 46.7 | 53.3 | 75.0 | +21.7 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 85.0 | 68.3 | 91.7 | +23.3 |
| CURB-65 Score for Pneumonia Severity | 96.7 | 65.0 | 98.3 | +33.3 |
| Wells' Criteria for Pulmonary Embolism | 76.7 | 28.3 | 78.3 | +50.0 |
| All 15 (4,096) | 49.8 | 56.7 | 65.0 | +8.3 |
| All 15 (2,048) | 43.1 | 52.8 | 64.9 | +12.1 |

- F scores 0.650 at 4,096 tokens, with seeds 0.680, 0.613, 0.660, 0.647, 0.640 and 0.660 and one reply at the cap, and 0.649 at 2,048. The bars of A11 on the score hold: above the submission's 0.567 and 0.528, and 15.2 points above the base's 0.498 (item bootstrap +9.9 to +20.4; the bar is 10.0).
- Paired F minus submission is +8.3 points at 4,096 tokens, standard error 2.9, bootstrap +2.7 to +14.0. At 2,048 it is +12.1, standard error 2.9, bootstrap +6.6 to +17.8.
- The collapse rule fails. GBS is 35.0 against the submission's 66.7, 31.7 points below, past the 20 allowed. It is not seed noise: F is below the submission on 8 of the 10 GBS notes (21 correct of 60 against 40 of 60), and per seed F scores 6, 2, 3, 3, 3 and 4 of 10 against the submission's 6, 7, 8, 5, 7 and 7.
  On the pinned notes every Flash-style candidate is below the submission on GBS (D 0.60, E 0.53, F 0.57, submission 0.70).
- FeverPAIN, 33.3 against 76.7 below the submission on the pinned notes, is 61.7 against 45.0 on the fresh notes.

### Gate F for F

F (checkpoint-390) is compared with the base model's scores from the run of Gate F for D, which has the same settings: thinking off, seeds 1 to 3. The allowed drop is the larger of 3 points and twice the base model's seed spread.

| Benchmark | Base | F | Drop (points) | Allowed | 95% interval of the drop |
|---|---|---|---|---|---|
| IFEval | 82.00 | 79.67 | 2.33 | 5.00 | -0.33 to 5.17 |
| GSM8K | 84.33 | 84.67 | -0.33 | 5.00 | -3.17 to 2.33 |
| GPQA Diamond | 61.28 | 66.16 | -4.88 | 3.00 | -9.26 to -0.51 |
| BFCL | 91.67 | 91.83 | -0.17 | 3.00 | -1.50 to 1.17 |

No benchmark drops past its allowance, so F passes Gate F. The seed 43 run was not made for F.

### Verdict on F

F passes the pinned bar, both score bars on the fresh notes, the 10-point gain over the base and Gate F. It fails the collapse rule on GBS. By A11 it is not eligible and is not swapped in. Candidate G (A13) is F with table-first rows for the GBS notes; F is the fallback by Austin's decision relayed by Red, with the GBS result disclosed.

## Candidate G

G is F's rows with the 78 Glasgow-Blatchford (GBS) notes on hint rows from the same teacher, written with a prompt that opens "Let's go through the Glasgow-Blatchford Bleeding Score criteria step by step.", writes out the 9 criteria with all their point bands and then takes the note criterion by criterion with a running total (A13). F's GBS rows were short tallies of 82 to 328 words, median 202, and F is 31.7 points below the submission on the GBS fresh notes.
G was designed after F's fresh result on the same fresh notes. Its fresh scores are therefore not a test on unseen data, which A13 says before the run.

The probe passed 18 of 20 replies. The full run of 312 replies, 4 for each of the 78 notes, passed 297, or 95.2%. The 15 that failed hold 12 self-corrections, 2 mentions of the reference and 1 reply under 350 words. There is no wrong answer.
75 of the 78 notes have a passing reply, all with at least 2; the other 3, medcalc-train-9640, 9701 and 9703, keep the dataset explanation. The replies are 309 to 509 words, median 421.

The row build gives 5,055 rows with the sha256 `95bb9b4b54b480f3b51bf128429c820c57ad5bbe41db1ba3120412ec3e1df497`: F's rows with the GBS notes changed to 150 hint rows and 3 dataset rows, and every row outside the GBS notes the same as F's. The overlap check (Green) found no match of any kind, no 13-word sequence shared by one of the 150 GBS or 144 APACHE II replies and an eval note, and none of the 20 GBS test notes among the 78 GBS training notes.
Training ran 1,058 s to checkpoint-396, epoch 2, seed 42. F ran 839.9 s for 5,024 rows. G has 1.4% more MedCalc words and ran at 1.49 samples a second against F's 1.86, so the extra time comes from the host. The time rule of A1 (1,097 s) holds.

### Pinned notes

Mean per calculator at 4,096 tokens over 10 notes and 3 seeds.

| Calculator | Submission | F | G | G minus submission (points) | G minus F (points) |
|---|---|---|---|---|---|
| FeverPAIN Score for Strep Pharyngitis | 0.77 | 0.33 | 0.53 | -23.3 | +20.0 |
| HAS-BLED Score for Major Bleeding Risk | 0.70 | 0.63 | 0.57 | -13.3 | -6.7 |
| Caprini Score for Venous Thromboembolism (2005) | 0.43 | 0.63 | 0.37 | -6.7 | -26.7 |
| Charlson Comorbidity Index (CCI) | 0.40 | 0.50 | 0.40 | +0.0 | -10.0 |
| Glasgow-Blatchford Bleeding Score (GBS) | 0.70 | 0.57 | 0.70 | +0.0 | +13.3 |
| HEART Score for Major Cardiac Events | 0.20 | 0.13 | 0.23 | +3.3 | +10.0 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 0.50 | 0.60 | 0.57 | +6.7 | -3.3 |
| Sequential Organ Failure Assessment (SOFA) Score | 0.17 | 0.33 | 0.23 | +6.7 | -10.0 |
| SIRS Criteria | 0.87 | 0.97 | 0.97 | +10.0 | +0.0 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 0.77 | 0.87 | 0.90 | +13.3 | +3.3 |
| PERC Rule for Pulmonary Embolism | 0.53 | 0.77 | 0.70 | +16.7 | -6.7 |
| Wells' Criteria for DVT | 0.67 | 0.93 | 0.83 | +16.7 | -10.0 |
| Wells' Criteria for Pulmonary Embolism | 0.47 | 0.67 | 0.70 | +23.3 | +3.3 |
| APACHE II Score | 0.37 | 0.60 | 0.67 | +30.0 | +6.7 |
| CURB-65 Score for Pneumonia Severity | 0.53 | 0.97 | 0.90 | +36.7 | -6.7 |
| All 15 (4,096) | 0.538 | 0.633 | 0.618 | +8.0 | -1.6 |
| All 15 (2,048) | 0.513 | 0.633 | 0.618 | +10.4 | -1.6 |

- G scores 0.618 at 2,048, 3,072 and 4,096 tokens, with seeds 0.560, 0.673 and 0.620 and no reply cut off. The pinned bar (above 0.538) holds, and so do the two stop rules of A13: APACHE II 0.67 against 0.30, GBS 0.70 against 0.50.
- Paired against the submission at 4,096 tokens, G is ahead by 8.0 points, standard error 3.0, item bootstrap +2.2 to +13.8. G is better on 54 notes and the submission on 31. Of the note-seed pairs 95 favour G and 59 the submission, McNemar exact p 0.0046.
  At 2,048 tokens the lead is 10.4 points, standard error 3.1, bootstrap +4.2 to +16.7, with 103 pairs against 56.
- G minus the base is +13.1 points, standard error 3.2, at 4,096 tokens and +18.7 at 2,048. G minus F is -1.6, standard error 2.3, bootstrap -6.0 to +2.9, 29 notes against 35 and p 0.58, which is no difference at this size. G minus D is +3.6, standard error 2.6.
- GBS per seed, of 10 notes: G 7, 9 and 5, the submission 7, 9 and 5, F 7, 6 and 4.
- Flash-style openings: 386 of the 420 replies to the 14 other calculators, 91.9%. All 30 APACHE II replies and 29 of the 30 GBS replies open Flash-style, with medians of 815 and 355 words. A11 dropped the style bar; the share is reported.

### Fresh notes, six sampling seeds

G was run on the fresh notes with seeds 1 to 6 in one run. The submission and the base are the pooled runs of A10, as for F. Means over 10 notes and 6 seeds, 4,096 tokens.

| Calculator | Base | Submission | F | G | G minus submission (points) |
|---|---|---|---|---|---|
| SIRS Criteria | 91.7 | 95.0 | 91.7 | 85.0 | -10.0 |
| Glasgow-Blatchford Bleeding Score (GBS) | 21.7 | 66.7 | 35.0 | 58.3 | -8.3 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 63.3 | 78.3 | 70.0 | 73.3 | -5.0 |
| APACHE II Score | 3.3 | 58.3 | 48.3 | 53.3 | -5.0 |
| Charlson Comorbidity Index (CCI) | 38.3 | 40.0 | 35.0 | 36.7 | -3.3 |
| Caprini Score for Venous Thromboembolism (2005) | 6.7 | 40.0 | 48.3 | 36.7 | -3.3 |
| HEART Score for Major Cardiac Events | 25.0 | 38.3 | 31.7 | 40.0 | +1.7 |
| Wells' Criteria for DVT | 46.7 | 70.0 | 85.0 | 78.3 | +8.3 |
| Sequential Organ Failure Assessment (SOFA) Score | 26.7 | 23.3 | 31.7 | 35.0 | +11.7 |
| PERC Rule for Pulmonary Embolism | 96.7 | 80.0 | 93.3 | 93.3 | +13.3 |
| HAS-BLED Score for Major Bleeding Risk | 46.7 | 53.3 | 75.0 | 75.0 | +21.7 |
| FeverPAIN Score for Strep Pharyngitis | 21.7 | 45.0 | 61.7 | 66.7 | +21.7 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 85.0 | 68.3 | 91.7 | 91.7 | +23.3 |
| CURB-65 Score for Pneumonia Severity | 96.7 | 65.0 | 98.3 | 93.3 | +28.3 |
| Wells' Criteria for Pulmonary Embolism | 76.7 | 28.3 | 78.3 | 73.3 | +45.0 |
| All 15 (4,096) | 49.8 | 56.7 | 65.0 | 66.0 | +9.3 |
| All 15 (2,048) | 43.1 | 52.8 | 64.9 | 65.9 | +13.1 |

- G scores 0.660 at 4,096 tokens, with seeds 0.653, 0.653, 0.673, 0.653, 0.680 and 0.647 and no reply at the cap, and 0.659 at 2,048. The score bars of A11 hold: above the submission's 0.567 and 0.528, and 16.2 points above the base's 0.498, against the bar of 10.0 (item bootstrap with `random.choices`, seed 0: +10.9 to +21.6; the gain table below, drawn with `compare`, seed 0, gives +11.0 to +21.7).
- Paired G minus submission is +9.3 points at 4,096 tokens, standard error 2.9, bootstrap +3.7 to +15.1. At 2,048 it is +13.1, standard error 2.9, bootstrap +7.6 to +18.9. G minus F is +1.0, standard error 1.8, bootstrap -2.6 to +4.7, 39 notes against 49 and p 0.60, which is no difference.
- The collapse rule holds. The largest gap below the submission is SIRS, 10.0 points, against the 20 allowed. GBS is 8.3 points below, against 31.7 for F, and it is 58.3 on the fresh notes from 35.0.
  G scores 4, 6, 6, 6, 7 and 6 of 10 on GBS per seed. FeverPAIN, HAS-BLED and Caprini, the other calculators that were below the submission on the pinned notes, are 21.7 above, 21.7 above and 3.3 below.

### Gain over the base model

G against the base model in the form of the submission's model card: the gain in points, the bootstrap 95% interval over notes (10,000 resamples, `compare` of `paired_stats.py`, seed 0), an exact McNemar test on the note-by-seed pairs, the pair test, and an exact sign test on each note's mean difference. The pinned notes have 3 seeds, the fresh notes 6 seeds for G and for the pooled base runs of A10. Both is the 300 notes.

| Notes | Cap | Gain | 95% interval | Pair test p | Note sign test p |
|---|---|---|---|---|---|
| Pinned 150 | 2,048 | 18.7 | 12.4 to 25.1 | below 0.0001 | below 0.0001 |
| Pinned 150 | 4,096 | 13.1 | 6.9 to 19.3 | below 0.0001 | 0.0002 |
| Fresh 150 | 2,048 | 22.8 | 17.4 to 28.3 | below 0.0001 | below 0.0001 |
| Fresh 150 | 4,096 | 16.2 | 11.0 to 21.7 | below 0.0001 | below 0.0001 |
| Both 300 | 2,048 | 20.7 | 16.6 to 24.9 | below 0.0001 | below 0.0001 |
| Both 300 | 4,096 | 14.7 | 10.6 to 18.9 | below 0.0001 | below 0.0001 |

- On the pinned notes at 4,096 tokens G scores 58.9 on the 120 risk notes, where the base scores 41.9, and 73.3 on the 30 diagnosis notes, where it scores 75.6. The pinned seed accuracies are 56.0, 67.3 and 62.0, a spread of 11.3 points.
- Over the 300 notes at 4,096 tokens the gain is 17.2 points on the 240 risk notes, interval 12.6 to 21.7, and 4.7 on the 60 diagnosis notes, interval -4.2 to 13.9.
- The 450 pinned replies average 528.9 tokens, 277.3 words, and the longest is 2,068 tokens, 957 words. G's rows were trained for 4.93 million reply tokens out of 12.83 million tokens processed, 396 optimizer steps.
- No epoch 1 pinned eval was run for G. The sha256 of the `rows.parquet` the trainer read is `85c2fc112f33ce2ebe7bdb74492aff0df75c24c9692295c36a4fe9eaf0d52830`.

### Gate F for G

G (checkpoint-396) is compared with the base model's scores from the run of Gate F for D, as for F. The allowed drop is the larger of 3 points and twice the base model's seed spread.

| Benchmark | Base | G | Drop (points) | Allowed | 95% interval of the drop |
|---|---|---|---|---|---|
| IFEval | 82.00 | 79.33 | 2.67 | 5.00 | 0.17 to 5.17 |
| GSM8K | 84.33 | 83.33 | 1.00 | 5.00 | -1.67 to 3.83 |
| GPQA Diamond | 61.28 | 67.17 | -5.89 | 3.00 | -9.93 to -2.19 |
| BFCL | 91.67 | 91.67 | 0.00 | 3.00 | -1.17 to 1.00 |

No benchmark drops past its allowance, so G passes Gate F.

### Second training seed

The same rows and recipe with seed 43, as A11 and A13 require: checkpoint-396 after 927.1 s, 1.35 times the submitted run's time. Pinned notes, 3 sampling seeds, 4,096 tokens.

| Model | Pinned, 4,096 | Pinned, 2,048 | Seeds | APACHE II | GBS |
|---|---|---|---|---|---|
| Submission | 0.538 | 0.513 | | 0.37 | 0.70 |
| G, seed 42 | 0.618 | 0.618 | 0.560, 0.673, 0.620 | 0.67 | 0.70 |
| G, seed 43 | 0.611 | 0.609 | 0.640, 0.580, 0.613 | 0.57 | 0.60 |

- Seed 43 scores 0.611 at 4,096 tokens, above the bar of 0.538, with no reply cut off. The mean of the two training seeds is 0.614.
- Paired against the submission at 4,096 tokens, seed 43 is ahead by 7.3 points, standard error 3.4, item bootstrap +0.7 to +14.0. It is better on 50 notes and the submission on 32. Of the note-seed pairs 96 favour seed 43 and 63 the submission, McNemar exact p 0.011.
  Against the base it is ahead by 12.4 points, standard error 3.3, bootstrap +6.0 to +19.1. Seed 43 minus seed 42 is -0.7, standard error 2.3, bootstrap -4.9 to +3.8, which is no difference.
- Seed 43 is below the submission on FeverPAIN by 13.3 points, HAS-BLED by 13.3, CHA2DS2-VASc by 10.0, Caprini by 10.0 and GBS by 10.0. Seed 42 was below it on FeverPAIN, HAS-BLED and Caprini. APACHE II is 56.7 for seed 43 and 66.7 for seed 42. The seed 43 run was not scored on the fresh notes.

### Verdict on G

G passes every rule of A11 and A13: the pinned bar at 0.618, the two stop rules with APACHE II at 0.67 and GBS at 0.70 against a floor of 0.50, both fresh score bars at 0.660 and 0.659, which is 16.2 points above the base, the collapse rule, Gate F, and the second training seed at 0.611. On the fresh notes the largest gap below the submission is 10.0 points, on SIRS, against 20 allowed.
The caveat of A13 stands: G was designed after F's fresh result on the same fresh notes, so its fresh scores are not a test on unseen data. Seed 43 is scored on the pinned notes, as the rule says, and Gate F measures other skills. The gain over the submission is 8.0 points on the pinned notes, standard error 3.0, and 9.3 on the fresh notes, standard error 2.9. It is 7.3 for the second training seed.
