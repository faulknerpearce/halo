# MedCalc note overlap, 2026-12-10

Does any MedCalc-Bench Verified training note repeat a test note? The row builder first compared only the first 200 characters of each note. This check compares every 13-word sequence of every risk and diagnosis training note against all 1,100 test notes.

`scripts/before_training/medcalc/check_note_overlap.py` lowercases a note and keeps its word characters, so punctuation and spacing cannot hide a copy. A training row is contaminated when at least 10% of its note's 13-word sequences occur in some test note. The 10% threshold sits in the gap between the largest share below it, 5.3%, and the smallest above it, 25%. `report.json` holds the counts and every flagged row with the test rows it shares sequences with.

| Input | Version |
|---|---|
| Training notes | `train_data.csv` of `nsk7153/MedCalc-Bench-Verified`, repo commit `58fc3de5`, SHA-256 `bd029257…`: 2,123 rows of the risk and diagnosis categories |
| Test notes | `test_data.csv` of the same repository, 1,100 rows, SHA-256 `9d296b09…` |

```bash
python -m scripts.before_training.medcalc.check_note_overlap --train <train_data.csv> --test <test_data.csv> --out report.json
```

## Result

| | Rows |
|---|---|
| Contaminated (10% or more of the note's sequences are in a test note) | 33 |
| of these, also caught by the 200-character prefix | 31 |
| of these, missed by the prefix | 2 (rows 6446 and 6642) |
| Share some sequence, below 10% | 218, the largest at 5.3% |
| Prefix match below the threshold | 0 |

The 31 prefix matches share 78% to 100% of their sequences with a test note. The two the prefix missed are copies of a test case with a reworded or edited opening: row 6642, a SIRS note, shares 577 of its 591 sequences with test row 313 and differs from it in a history of "four-day" against "threeday"; row 6446, a CURB-65 note, shares 25% with test row 524, where the first sentence is reworded. The 218 rows below the threshold share a few sequences of the stock phrasing the generated notes have in common.

## What the builder does

`build_rows` in `scripts/before_training/medcalc/build_answer_rows.py` drops a row whose note opens like a test note and, after this check, a row whose note reaches the threshold. The 2,123 rows become 2,090 after both filters (31 by prefix, 2 by sequences), and no row is dropped for length.
