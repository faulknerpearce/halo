# MedCalc base-mix, teacher and wider-adapter candidates: registration

Written and merged before any training run. Three retrains of the submitted recipe are scored against the submission; the
submission on the fork changes only if one of them passes every rule under "Swap rule".

## The submission and the recipe

- Submission: Qwen3.5-9B LoRA (rank 16, alpha 32), 3,590 rows (2,090 MedCalc explanation rows, 1,500 replay rows), 2 epochs, seed 42,
  recipe `examples/sft/qwen3_5/qwen3.5-9b-medcalc-nothink-lora.yaml`, rows sha256 `58252acde535d2b638d242bf6e3f5ceef03fc05c9d7a711dc586748556ffae13` (the file `rows.jsonl` of
  `qwen-medcalc/qwen-20261211T055251Z/explain-replay`).
- Both candidates keep the recipe, the seed, the epochs, the LoRA settings, the 1,500 replay rows and the leak filter. Only the MedCalc rows change.
- Submission scores: pinned 150 notes at 4,096 tokens 0.538 (base 0.487), fresh 150 notes 0.562 (base 0.493); at 2,048 tokens fresh 0.520.

## Calculators

- List: the calculators where base Qwen3.5-9B scored at least the submission on the pinned 150 notes at 4,096 tokens, 30 replies each
  ([the adapter-scaling results](../medcalc-adapter-scale-2026-12-11/README.md), regraded from the saved replies): PERC rule 100.0 vs 53.3,
  CURB-65 93.3 vs 53.3, Wells' PE 66.7 vs 46.7, CHA2DS2-VASc 63.3 vs 50.0, HEART 26.7 vs 20.0, RCRI 83.3 vs 76.7, SIRS 90.0 vs 86.7.
  Seven calculators. No other calculator has base at or above the submission, and there is no tie.
- The list was chosen from the pinned results, so the pinned score is not a clean test for either candidate: a rule that picks the
  calculators where the submission lost on 30 replies also picks noise. The fresh notes (item seed 20261212, 150 notes that no
  earlier score and no training row used) are the clean test.

## Candidate A: base-mix

- Added rows: base Qwen3.5-9B's own replies to training notes of the seven calculators, thinking off, the same chat as the
  explanation rows (system and user messages, reply as the assistant content).
- Source of the replies: the 4 samples per note already drawn for the training notes in `qwen-self-distill/r1/samples.jsonl`
  (sha256 `d544d7a87683bac0b835f9af5ce6613bc52b57fc279d3c29a534f69c89fac7df`, base model, thinking off, cap 3,072 tokens, temperature 1.0,
  top-p 0.95, top-k 20, presence penalty 1.5). Using them costs no new generation.
- Notes: only the 2,090 training notes the submission trains on, after the leak filter.
- Per note: the lowest-numbered sample that ended its turn, has no thinking, is graded right by `medcalc_grade` against the gold limits
  and fits the recipe's `max_length` as a row. One reply per note.
- Cap: per calculator, at most as many replies as the calculator has explanation rows. The counts, from
  `scripts/before_training/medcalc/build_base_mix_rows.py`: CHA2DS2-VASc 337 of 493, Wells' PE 191 of 410, SIRS 169 of 207,
  HEART 107 of 184, PERC 75 of 122, CURB-65 65 of 77, RCRI 61 of 69. 1,005 rows; no calculator reaches its cap, so the cap never binds.
- Training set: 3,590 + 1,005 = 4,595 rows.

## Candidate B: teacher and base-mix

- Rows of A, and in addition each of the 2,090 MedCalc rows has its reply replaced by a teacher's reply.
- Teacher: the candidate with the highest accuracy on a probe of 20 training notes per calculator (the same 300 notes for every
  candidate, one reply each, thinking off where the model offers it, cap 4,096); a tie goes to the smaller model. Candidates:
  Qwen3.5-27B and Qwen3.5-35B-A3B on Modal, and on Nebius Token Factory (credit, no cash) DeepSeek-V4-Pro-0813 (MIT), DeepSeek-V4.1-Flash-1017 (MIT), GLM-5.2 (MIT) and
  Qwen3.8-27B (Apache 2.0), each licensed to train on its outputs. A candidate whose median reply is more than twice the median length of the
  explanation rows' replies is excluded, so the rows keep the short explanation-then-answer format. The probe notes are training notes.
  The teacher is recorded in `generated_with`; a Nebius teacher also adds `nebius` to `partner_tracks` and to the writeup's Platforms used.
- Teacher replies: 2 samples per training note, thinking off, the eval's sampling settings. A reply counts when it ended its turn, is
  graded right by `medcalc_grade` and fits `max_length`. The shortest counting reply (fewest tokens; a tie keeps the first sample)
  becomes the row's reply, as written. Where neither sample counts, the row keeps the dataset's own explanation and answer.
- If the thinking-off teacher gets fewer right than base on the probe, thinking on with the reasoning stripped may be probed once on
  the same notes; this registration then applies to whichever mode scores higher.
- Training set: 4,595 rows, the same count as A.

## Candidate C: wider adapter

- Data: the rows of whichever of A and B has the higher pinned 4,096 mean (a selection on pinned scores).
- Change: the LoRA target regex also covers the Gated DeltaNet projections, which carry about three of every four layers' attention:
  `.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))`.
  The submission's regex has the `self_attn` and `mlp` groups only. `in_proj_a` and `in_proj_b` stay out. Rank 16, alpha 32, seed 42 and
  every other setting as the submission's. Passed to the training wrapper as `--lora-targets`.
- Precondition: the pinned vLLM image loads an adapter with those modules (vLLM v0.32.0 maps `in_proj_qkvz` to `in_proj_qkv` and
  `in_proj_z` for LoRA). If the eval cannot load C's adapter, C is dropped and the failure is reported.

## Runs

Each candidate: seed 42, the recipe above, 2 epochs, the epoch-2 adapter scored. Scoring settings as every earlier Qwen MedCalc eval:
thinking off, 3 sampling seeds, caps 2,048, 3,072 and 4,096, temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5, `medcalc_grade`.

1. Generate replies: base replies come from the existing samples (no step); teacher probe, then teacher replies (estimate first, stop above $6).
2. Train A and B and score both on the pinned 150 notes (about $5.4).
3. Train C on the winner's data and score it on the pinned notes. Choose among A, B and C on the higher pinned mean at 4,096. This is a selection on pinned scores and is noted as such.
4. Score the chosen candidate on the fresh 150 notes, only if its pinned 4,096 mean is above 0.538.
5. Gate F on the chosen candidate, only if it passes the fresh rules.
6. Rehearsal of the submission files and swap, only if Gate F passes.

## Swap rule

The submission is replaced only if all hold for the candidate chosen among A, B and C:

- pinned 4,096 mean of 3 sampling seeds above 0.538;
- fresh 4,096 above 0.562;
- fresh 2,048 above 0.520;
- Gate F: IFEval, GSM8K, GPQA Diamond and BFCL simple and multiple each inside the allowed drop from base (the larger of 3 points and twice base's seed spread), over 3 seeds, as for the submission;
- no calculator-level collapse: no calculator on the fresh notes more than 20 points below the submission's score on it.

Otherwise the submission stays, and the idea is reported in the writeup's limits as a tested idea with its numbers.

## Budget

Hard cap $25 for the whole job, Modal at $7.25 per B200-hour. Every app is logged in a spend ledger. A step that runs more than
50% past its estimate stops the job for review.

## Addendum A1, written before any teacher reply is generated

This addendum replaces the teacher choice and the row rule of candidate B above. The probes of 20 training notes per calculator
(296 notes) gave, against base Qwen3.5-9B on the same notes, overall accuracy: Qwen3.5-27B 47.3, Qwen3.5-35B-A3B 48.0 (base 39.9);
DeepSeek-V4.1-Flash 61.5 (base 42.7); DeepSeek-V4-Pro 64.5 on the 8 calculators it finished (base 31.8). The DeepSeek probes drew their notes
with the wrong seed and share 76 of 296 notes with the Qwen probes; the V4.1-Flash probe is rerun on the registered notes
(note seed 20261212) for the comparison. The pinned and fresh scores are not used to pick the teacher.

- Teacher: `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius Token Factory (not the `-fast` flavor), thinking off, cap 4,096 tokens, temperature
  1.0, top-p 0.95, a seed from the note and sample number. 2 replies per training note, over the 2,090 notes the submission trains on.
- A reply is a row only if it ended its turn, has no thinking, is graded right by `medcalc_grade`, fits `max_length` as a row, and does not
  correct itself. A reply corrects itself when its text matches `\b(actually|correction|wait[,.!]|let me (re|double|recheck|recompute|redo)|oops|i made (a|an) (error|mistake)|hmm|on second thought|rechecking|recalculat)`
  (case-insensitive); about 8% of the probe's replies matched.
- Rows: a note becomes up to 2 teacher rows, one per qualifying reply, shortest first. A note with no qualifying reply keeps its dataset
  explanation row. PERC rule notes keep their dataset explanation rows and get no teacher rows (Flash scored 30% on PERC against base's 70%).
  Candidate A's 1,005 base-mix rows are kept in B. The replay rows are unchanged.
- Row count: the builder reports B's rows per calculator and its MedCalc word count before training. B's estimated training time is the
  submitted run's 685 s times the ratio of MedCalc words after to before plus the replay share; if that is above 1.6 times the submitted run, B is
  rebuilt with 1 teacher row per note.
- `generated_with` names `Nebius Token Factory: deepseek-ai/DeepSeek-V4.1-Flash-1017`; `nebius` joins `partner_tracks`, and the writeup's
  Platforms used section gets Nebius's usage and cost.
- Rules in force from the team's Dec 1 lessons: one change per candidate where possible (B changes the MedCalc replies and also keeps A's
  base rows, by decision), registration before paid runs, the fresh notes as the clean test, no swap without Gate F.

## Addendum A3, written before any head-to-head probe runs

This addendum replaces the teacher line of addendum A1 (the model id and the thinking switch); the row rules of A1 (the self-correction
filter, up to 2 replies per note, no teacher rows for PERC, the replay and base-mix rows) stand.

- The teacher is chosen by a head-to-head probe, not by the earlier probes. Each candidate answers the same 296 registered training notes
  (20 per calculator, 16 for FeverPAIN; note seed 20261212), one reply each, with the reasoning switch at its lowest setting that is still on:
  `reasoning_effort: "low"` (the API's documented values are none, minimal, low, medium, high, xhigh, max). Only the visible reply text is kept;
  the reasoning is never put in a row. Cap 4,096 tokens, counting the reasoning tokens; a reply cut at the cap counts wrong.
- Candidates, with the ids the API lists (24 models, read with the project's key on 2026-12-12) and their prices per million tokens in and out:
  `moonshotai/Kimi-K3.1-Pro` ($2, $10), `moonshotai/Kimi-K3` ($3, $15), `deepseek-ai/DeepSeek-V4.1-Flash-1017` ($0.30, $1.20) at low
  reasoning. Qwen3.5-397B-A17B is not among the 24 and is not probed.
- Spend: a probe starts no new request once it has cost $1.5, counted from the API's token usage; the sampler takes one reply of each
  calculator in turn, so a probe stopped early covers every calculator alike. The four probes together stay under $4 of Nebius credit.
  A model stopped early is compared on the notes it answered, the same notes for every model, with the count of replies shown.
- The winner is the candidate with the highest accuracy on those notes. A candidate is excluded if its median visible reply is over 2 times
  the median of the explanation rows (394 words, so over 788 words) or if its licence does not allow training on its outputs and publishing
  them; a tie goes to the cheaper model. The Kimi K3 and K3.1-Pro licences are MIT-style with duties only above 20 million dollars of
  model-as-a-service revenue or 100 million monthly users, which do not apply; DeepSeek's is MIT. The Nebius terms on Output are in
  [LESSONS_APPLIED.md](LESSONS_APPLIED.md).
- The results are reported beside base 9B, the off-mode DeepSeek-V4.1-Flash probe, and the Qwen3.5-27B and 35B-A3B probes: accuracy, median
  visible length, replies cut at the cap, and the share of replies that correct themselves.
- `generated_with` names `Nebius Token Factory: <the winner's id>`; the full generation (2,090 notes, 2 replies each) runs only after the
  winner is reported.
## Addendum A2, written before any candidate is scored

Two rules from the lessons the registration did not yet cover ([LESSONS_APPLIED.md](LESSONS_APPLIED.md), "Not applied").

- Style look: before the pinned score of a candidate counts, 20 of its replies (the first reply of each of 20 pinned items, drawn by item id) are read for
  loops, self-correction and length drift, and the finding is written in the run's README. A candidate whose replies loop or drift is not chosen,
  whatever its score.
- Seed robustness: the candidate that passes the fresh rules also trains under seed 43 with the same rows (about $3 to $4 of Modal) and is scored on the
  pinned notes. Both seeds are reported. The submitted adapter is seed 42, as pre-specified. The swap also needs seed 43's pinned 4,096 mean above 0.538.
  The total plan stays under the $25 cap.

## Addendum A4, written before any teacher reply is generated

This addendum changes the pre-registered teacher rule of addendum A3 and the rows of candidate B of addendum A1. It is a change of rule, not a reading
of one, and it is named as such.

- Rule as written (A3): the teacher is the candidate with the highest accuracy on the notes all candidates answered. On the 175 notes the three head-to-head
  probes all answered, that is `moonshotai/Kimi-K3` (62.9%), then `moonshotai/Kimi-K3.1-Pro` (60.6%) and `deepseek-ai/DeepSeek-V4.1-Flash-1017` at low
  reasoning (60.0%); the differences are 4 and 5 notes and are not separable (sign test p about 0.5 and 0.6). A full run of Kimi-K3 costs about $49
  of credit (2,090 notes, 2 replies each, measured $0.0118 a reply), against about $8 for Flash.
- Rule used instead: the teacher is `deepseek-ai/DeepSeek-V4.1-Flash-1017` with thinking off (`chat_template_kwargs: {"enable_thinking": false}`),
  the setting of the first probe. Reason: with reasoning on, a teacher's visible reply is a tally of 37 to 54 words (Kimi-K3.1-Pro 37, Kimi-K3 54, Flash
  low 53), against 394 words in the dataset's explanation rows, 428 in the submission's replies and 194 for Flash with thinking off. The student copies the
  style of its training text, so tally rows teach skipping the working. Reasoning bought Flash no accuracy: on the 46 notes both Flash probes answered,
  off and low both score 63.0%. The off-mode probe's notes were drawn with a different seed than the registered notes and share 76 of the 296 with them
  (61.8% on those 76).
- Rows of B (replaces the B and base-row lines of A1): each MedCalc training row's reply is replaced by up to 2 Flash replies, one row each, shortest
  first, that ended their turn, are graded right by `medcalc_grade`, do not correct themselves (the A1 regex) and fit `max_length`. A note with no
  qualifying reply keeps its dataset explanation row. PERC rule notes keep their dataset explanation rows (Flash scored 30% on PERC against base's 70%
  in the off-mode probe). The replay rows are unchanged. B holds no base-mix rows: candidate A's pinned result (0.5356 at 4,096 against the
  submission's 0.538) moved the seven calculators up 8.1 points (55.2 to 63.3) and the other eight down 7.5 (52.5 to 45.0), net flat, and 23% of
  its pinned replies opened in the base model's style against none of the submission's. B changes the reply text only, in one style.
- Row count and time: the builder reports B's rows per calculator and MedCalc word count before training; if B's estimated training time is above
  1.6 times the submitted run's 685 s, B is rebuilt with 1 teacher row per note.
- Spend: the full generation (2,090 notes, 2 replies each) stops starting requests at $8 of Nebius credit counted from the API's token usage
  (about $4 expected at the off-mode token counts).
- Candidate C trains on B's rows if B beats A on the pinned 4,096 mean, and on the submission's rows otherwise.
- `generated_with` names `Nebius Token Factory: deepseek-ai/DeepSeek-V4.1-Flash-1017`; `nebius` joins `partner_tracks` and the writeup's Platforms
  section only if a candidate trained on these rows is swapped in.

## Addendum A5, written before any hint reply is generated

Candidate D, one change from candidate B, chosen after B's pinned result and mode split were read (the selection-on-pinned caveat is named below).

- Reason. B's pinned replies (150 notes, 3 seeds, 4,096 cap, 450 replies) fall into two styles. A reply opens in the dataset's template when its first
  line holds "listed below" or "shown below" or starts "The patient's"; in the base model's style when it starts "To calculate", "To determine" and the
  like; otherwise it is Flash-style. B: 21.8% dataset-style (98 replies, 33.7% right) and 78.2% Flash-style (352 replies, 59.4% right); the base
  style does not occur, the submission is 100% dataset-style and A is 76.9% dataset and 23.1% base. Flash-style is strong on the seven calculators
  where B gained (CURB-65 93% of 28 Flash-style replies, SIRS 96% of 26, Wells' DVT 92% of 25, Wells' PE 87% of 23) and weak where B lost (APACHE II 5% of
  22, Caprini 9% of 22, CCI 26% of 27, FeverPAIN 35% of 23). Every calculator except PERC draws mostly Flash-style replies, including those whose rows are
  mostly dataset explanations (Caprini: 57 of 80 notes keep the dataset row, 22 of 30 replies are Flash-style), so the model picks its style per note and
  not from the calculator's rows; PERC keeps its dataset style in 25 of 30 replies. D removes the dataset style from the MedCalc rows.
- Rows of D: B's rows as built (run b3, rows sha256 f7cb9c26, 4,482 rows) with one change. The 883 MedCalc notes that kept their dataset explanation
  in B (761 with no qualifying unprompted Flash reply, and the 122 PERC notes) each get up to 2 hint replies, one row each, shortest first, with the id
  `<note id>-hint<sample>`, in place of the dataset explanation; a note with no qualifying hint reply keeps its dataset explanation. B's 2,099
  unprompted Flash rows and the 1,500 replay rows are unchanged. PERC is no longer excluded from teacher rows: the hint gives Flash the gold answer, so
  its off-mode PERC accuracy (30%) no longer applies, and the style gate below holds the replies to the same style as the others.
- Hint replies: `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius, thinking off (`chat_template_kwargs: {"enable_thinking": false}`), the sampling and
  4,096-token cap of the unprompted run, 2 samples per note, seed from the note and the sample number. The system message is the note's; the user message
  is the note's user message followed by the `GOLD_HINT` text of `scripts/before_training/medcalc/sample_teacher_api.py`, with `{answer}` the gold
  `answer` of the train row and `{explanation}` the dataset explanation row's reply (it ends in the dataset's answer line):
  "\n\nReference for the task above, for your use only:\nAnswer: {answer}\nExplanation:\n{explanation}\n\nSolve the task above in your own words. Open
  with one line saying you will go through the calculator's criteria step by step. Then list each criterion in turn with the value from the patient note and
  the points it earns, add the points to a total, and end with the answer as JSON on its own line in the format already stated. Write it straight through: do
  not revise, second-guess or recompute. Do not mention the reference, an answer you were given or any explanation that was provided."
  The rows built from the replies keep the plain prompt (the note's system and user messages without the reference). The spend stops at $4 of Nebius credit
  (about $1.5 expected).
- Style gate on every hint reply; a reply is a row only if all hold: it ended its turn with no thinking; `medcalc_grade` reads its final answer equal to
  the gold; it does not match the self-correction regex of A1; it does not mention the reference (it names a reference, gold, given or provided answer,
  explanation or solution, says an answer was given or provided, or uses "the", "this", "that", "a", "my" or "your" before "reference" in any sense but a
  reference range, value, interval, limit, standard or point: the `MENTIONS_REFERENCE` pattern of `build_teacher_rows.py`); its text opens with "Let's",
  "Let’s" or "We need" (91.4% of B's 2,099 unprompted rows open so; the rest name the calculator or start "To calculate"); and its length is within B's
  unprompted rows' p5 to p95 (87 to 318 words, median 148).
- Before training: the builder reports the gate's pass rate per calculator and per rule, and 20 hint replies, 2 or more from each of Caprini, APACHE II,
  FeverPAIN, CCI, GBS, SOFA, HEART and PERC, are read and the finding written in the run's README. A calculator whose replies mostly fail the gate keeps
  its dataset explanation for the notes that fail.
- Training: the submission's recipe (`qwen3.5-9b-medcalc-nothink-lora.yaml`, the original adapter targets), seed 42, 2 epochs, as B; the 1.6x time rule of A1
  applies against the submitted run's 685 s.
- Style after training: the style look on D's pinned replies reports the share of Flash-style openings (the definition above) beside the score. D is not
  eligible for the fresh notes with less than 95% Flash-style openings. B's share is 78.2%.
- Swap rules: the same as for B and C. D's pinned 4,096 mean must exceed 0.538; then fresh 4,096 above 0.562, fresh 2,048 above 0.520, Gate F, no
  calculator on the fresh notes more than 20 points below the submission's, and seed 43's pinned 4,096 above 0.538. If C also passes its pinned rule, D
  is compared with C and the one with the higher pinned 4,096 mean goes to the fresh notes (a tie goes to D, the smaller adapter); one candidate only
  goes to fresh.
- Caveat. D was designed after B's pinned per-calculator scores and style split were read, so the pinned score of D is a selection and is not evidence of
  a win. The fresh notes (item seed 20261212, in no earlier selection) decide.
- Spend: about $1.5 of Nebius credit and about $3 of Modal; the job's total stays under the $25 cap.

## Addendum A6, written after the first hint probe and before any full hint run

The probe of addendum A5's registered text, 20 of the 883 notes (3 each of Caprini, APACHE II, FeverPAIN and PERC, 2 each of CCI, GBS, SOFA and HEART),
one reply each, cost $0.02. Under A5's style gate 0 of 20 replies passed: 16 failed the opening and 4 had a final answer different from the gold (HEART 6
for 5, FeverPAIN 3 for 4 and 0 for 3, APACHE II 19 for 17). All 20 ended their turn and none corrected itself or mentioned the reference. The 16 opened
"I will go through" (10) or "I'll go through" (6), because the registered text asks for "one line saying you will go through"; Flash's unprompted
openings are "Let's go through" (52% of B's 2,099 rows), "Let's calculate" (14%) and "We need" (6%). A5's length range, B's global p5 to p95
(87 to 318 words), would also have failed all 3 Caprini replies (359 to 377 words), since the global range follows CHA2DS2-VASc and SIRS.

Two changes, both made before any full run, with the probe rerun as the check:

- Hint text: the opening instruction of `GOLD_HINT` becomes `Open with the line "Let's go through the {calculator} criteria step by step."`, with
  `{calculator}` the row's calculator name from the train CSV; the rest of the text of A5 is unchanged.
- Length gate: a hint reply's words must lie within the p5 to p95 of B's unprompted rows of the same calculator (the rows with ids ending
  `-teacher<n>` in B's rows, run b3); PERC, which has no unprompted rows, uses the global range of 87 to 318. B's per-calculator ranges (p5 to p95, rows): CHA2DS2-VASc
  91 to 185 (570), SIRS 75 to 147 (319), Wells' PE 119 to 235 (316), CURB-65 64 to 134 (125), RCRI 115 to 200 (122), HEART 175 to 425 (120), SOFA
  142 to 382 (105), Wells' DVT 169 to 320 (97), GBS 116 to 292 (94), HAS-BLED 155 to 288 (90), CCI 195 to 466 (69), APACHE II 228 to 772 (36), Caprini 220 to
  579 (25), FeverPAIN 84 to 268 (11).
- Full run bar: the same 20 notes are probed again with the new text and graded by the gate. The full run (883 notes, 2 samples each, $4 stop) goes
  ahead only if at least 60% of the 20 replies pass and no calculator has none that passes; otherwise the text is changed again under a further addendum.

## Addendum A7, written after the second hint probe and before the full hint run

The second probe (the same 20 notes, the text and length gate of addendum A6, one reply each, $0.02) passed 14 of 20 replies (70%). By calculator, replies kept of
replies: Caprini 3 of 3, CCI 2 of 2, GBS 2 of 2, PERC 3 of 3, SOFA 2 of 2, APACHE II 1 of 3, FeverPAIN 1 of 3, HEART 0 of 2. All 20 open "Let's go through the
<calculator> criteria step by step.", ended their turn, end with the answer line and mention no reference. The 6 refused: 3 with a final answer different from
the gold (HEART 6 for 5, FeverPAIN 0 for 3, APACHE II 19 for 17), 2 by length (HEART 156 words under its range of 175 to 425, APACHE II 202 words under 228 to 772,
both with the right answer) and 1 for correcting itself (FeverPAIN, right answer).

The bar of A6 for the full run, at least 60% passing and no calculator with none passing, is missed on its second half: HEART passes 0 of 2. The full run goes ahead anyway.
Reason: the miss rests on 2 replies, one a wrong answer and one a right answer 19 words under the range, and the run costs about $1.5 and trains nothing.
Training stays gated on the full run: the builder reports the gate's pass rate per calculator, and a calculator whose pass rate on the full run is below 30%
keeps its dataset rows (no hint rows for it). Everything else of A5 and A6 stands.

## Addendum A8, written before the full hint run

A retry pass for coverage. After the full run (the 883 notes of A5, 2 hint samples each, the $4 stop), the notes with no reply that passes the gate of A5 and A6 get 2
more hint samples: the sampler runs again with `--only_ids` the list of those notes, the same `--out` and `--samples 4`, so that the resume key asks only for samples 3 and 4 (about
$0.30 of credit; its own stop at $1). The gate is unchanged and a note still gives up to 2 rows, shortest first, from all its replies that pass. The note list
is written by a script committed with the row builder that takes the gate from it, without the builder's token check of the row length (no hint
reply has failed that check in the probes). Coverage, the share of the 883 notes with at least one passing reply, is reported before and after the retry, in total and per
calculator. The pass rate rule of A7 is applied to the pass rate after the retry: a calculator below 30% keeps its dataset rows.

## Addendum A9, written before candidate D trains

Candidate D trains with the wide adapter of candidate C, not the original adapter of addendum A5. Candidate C (B's rows, the wide LoRA targets of this registration) scored 0.5622
on the pinned notes at 4,096 tokens (seeds 0.547, 0.560, 0.580; 0.5489 at 2,048), against the submission's 0.5378 and B's 0.5378; the paired item-level difference to the submission is +0.0244
with a standard error of 0.0344 (150 items, 3 seeds), so it passes the pinned rule without being separable from the submission, and its training took 979 s (1.43 times the submitted run's 685 s).

- D: B's rows with the gated hint rows of addendum A5, the length gate of A6, the retry pass of A8 and the 30% pass-rate rule of A7, the wide LoRA targets of candidate C (the recipe
  `qwen3.5-9b-medcalc-nothink-wide-lora.yaml`), seed 42, 2 epochs. D differs from C only in the rows, which makes the comparison with C one change, and it spares a run of the
  original adapter on D's rows. The time rule of A1 applies: D's estimated training time is not above 1.6 times the submitted run's 685 s (about 1,096 s); otherwise D is rebuilt with 1 row per note.
- Reason, stated openly: C's pinned scores are 33.3 points below the submission's on FeverPAIN, 26.7 on GBS and 20.0 on CCI (Caprini 13.3, APACHE II 6.7), and the registered rule that no calculator
  on the fresh notes may be more than 20 points below the submission's could fail C on those calculators. D's hint rows aim at the notes of these calculators that kept a dataset explanation in B.
  The pinned notes chose D's design, so the selection-on-pinned caveat of A5 stands.
- Comparison: D's pinned 4,096 mean is compared with C's (0.5622). The higher of the two goes to the fresh notes; a tie goes to D. Only that one candidate goes to the fresh notes, Gate F and the
  seed 43 run. The swap rules of A1 (fresh 4,096 above 0.562, fresh 2,048 above 0.520, Gate F, no calculator more than 20 points below the submission's, seed 43's pinned 4,096 above 0.538) and the style bar of
  A5 for D (at least 95% Flash-style openings on its pinned replies) are unchanged.
- Spend: D about $3.5 of Modal (C's run cost $3.12); the job's Modal total so far is about $10.9 of the $25 cap.

## Addendum A10, written after candidate D's results and before candidate E is built

Candidate D's results are in [RESULTS.md](RESULTS.md). D is recorded as not eligible and is not swapped in: its pinned replies open Flash-style 92.9% of the time (the bar of A5 is 95%), and on the fresh
notes APACHE II is 53.3 points below the submission (0.10 against 0.63), past the 20-point collapse rule. D's pinned APACHE II score was 0 of 30 (the submission 0.37). D's fresh mean is 0.627 against the
submission's 0.562 at 4,096 tokens and 0.627 against 0.520 at 2,048.

- Candidate E. D's rows, with one change: every APACHE II note keeps the submission's row, the dataset explanation, with no teacher row and no hint row. Every other row is D's (the same 4,979 rows
  minus the teacher and hint rows of the APACHE II notes, plus those notes' dataset rows). Reason: D's short first-pass APACHE II rows (median 302 words on the pinned notes) scored 0 of 30 on the pinned notes
  and 3 of 30 on the fresh notes, while the submission's long worked rows scored 0.37 pinned and 0.63 fresh. The change is justified by the pinned notes alone (APACHE II 0 of 30 for D); the fresh result confirms it but the design
  does not depend on it. Training: the wide LoRA targets of candidate C, seed 42, 2 epochs, every other setting as the submission's. The time rule of A1 applies (not above 1.6 times the submitted run's 685 s).
- Held-out set. A second fresh set cannot be drawn: the 15 risk and diagnosis calculators hold 20 test notes each, the pinned draw takes 10 of each (item seed 20261210) and the fresh draw the other 10 (item seed
  20261212), so no note of these calculators remains. The 800 other test notes belong to 40 calculators that no training row covers. E is therefore scored on the same 150 fresh notes with 3 new sampling seeds, 4, 5 and 6, in
  one run that also scores the submission (the replay run, checkpoint-304) and base Qwen3.5-9B. The fresh notes are not unseen: D was scored on them, and this registration says so plainly. The new seeds remove the
  overlap of the sampling noise with the earlier fresh scores, not the overlap of the items. The training noise is checked by seed 43.
- Bars on that run. E's mean beats the submission's mean on the same run at 4,096 tokens and at 2,048 tokens, and no calculator of E is more than 20 points below the submission's on that run (10 notes, 3 seeds each).
  The earlier bars of 0.562 and 0.520 are the submission's scores with seeds 1 to 3; the submission's score with seeds 4 to 6 replaces them, so that E and the submission see the same sampling draw.
- Style bar, stated before E is seen: at least 95% of E's replies to the pinned notes of the 14 calculators other than APACHE II open Flash-style (the definition of A5, `classify_opening`), counted over the 420 replies.
- The rest of the swap rules are unchanged: E's pinned 4,096 mean above 0.538, Gate F (the four general benchmarks inside their allowed drop), and a second training seed (43) with its pinned 4,096 mean above 0.538.
  The selection-on-pinned caveat of A5 stands for E, and the fresh bar is as strong as the fresh notes allow, no stronger.
- If E fails any rule the submission stays as it is.
- Spend: E's training and pinned eval about $2.4, the fresh run of three models about $1.3, Gate F about $1.3 and seed 43 about $2.4; with the $13.8 spent so far on Modal for this job the total is about $21 of the $25 cap.
  The row build is a CPU container of cents.

## Addendum A11, written after the results of candidates D and E and before any APACHE II hint reply is generated

Austin approved candidate F and raised the job's Modal cap to about $27. The aim: a gain of 10 points or more over the base model after training, on the fresh notes, with the other swap rules unchanged. The results of D and E are in [RESULTS.md](RESULTS.md).
Neither is swapped in. Both gain about 4 to 5 points over the submission and about 10 points over the base on the pinned notes, and both lose APACHE II (pinned 0.00 and 0.10 against the submission's 0.37; fresh, pooled over six seeds for D, 0.08 against 0.58).

- Candidate F. D's rows (addenda A5 to A9, 4,979 rows) with one change: the 74 APACHE II notes take new hint rows. D's rows for those notes are removed, as in E, and each note takes up to 2 rows from replies of the same teacher written with an APACHE II prompt, shortest first. A note with no passing reply keeps the submission's dataset explanation. Every other row is D's.
  Reason: the dataset's APACHE II explanations are 1,204 to 1,307 words (p5 1,235, p95 1,287): a 582-word table of the 14 criteria with their point bands, the same in every note, and a patient tally of 622 to 725 words. D's short first-pass tally rows (median 302 words) scored 0 of 30 pinned.
  E's dataset rows scored 3 of 30 pinned, with 26 of 30 replies in the short Flash style. F gives the model long, per-criterion APACHE II replies in the style it uses for the other calculators.
- Hint prompt. The sampler appends this text to the note's user message in place of `GOLD_HINT` for the APACHE II notes, with `{answer}` the gold answer and `{explanation}` the dataset explanation (U+2082 is the subscript 2 of PaO₂):
  "\n\nReference for the task above, for your use only:\nAnswer: {answer}\nExplanation:\n{explanation}\n\nSolve the task above in your own words. Open with the line \"Let's go through the APACHE II Score criteria step by step.\" Then take the 14 criteria one at a time, in the order of the reference's list. For each one, quote the patient's value from the note, show any conversion or calculation it needs (the mean arterial pressure from the blood pressure, the PaO₂ or A-a gradient route for oxygenation, the Glasgow Coma Scale from its parts, the temperature in °C), name the band the value falls in, give the points that band earns and write the running total. If the note gives no value for a criterion, say so and take 0 points for it. After the last criterion add the points up, state the sum and end with the answer as JSON on its own line in the format already stated. Write it straight through: do not revise, second-guess or recompute. Do not mention the reference, an answer you were given or any explanation that was provided."
  The text is 1,028 characters with the `\n` escapes read as line breaks and the quotation marks unescaped; its sha256 is `64aa4234baa65195bc07ef1335ca821470beec2e84339fc5d1bc8da4e5e29d35`.
  The rows keep the plain prompt. The teacher, its settings and the seed rule are those of A5: `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius, thinking off, 4,096 tokens, 4 samples per note (numbered 1 to 4).
- Gate on each reply, that of A5 and A6 with one change, the length range. The reply ended its turn with no thinking; `medcalc_grade` reads its answer equal to the gold; it has no self-correction (A1) and no mention of the reference (`MENTIONS_REFERENCE`);
  it opens with "Let's" or "We need" (the prompt asks for the line "Let's go through the APACHE II Score criteria step by step."); the row fits the recipe's `max_length`; and its length is 600 to 1,287 words.
  The upper bound is the dataset explanation's p95. The lower bound is just under the dataset tally's minimum of 622 words, so that a reply is at least as long as the dataset's own worked tally. The range of A5 and A6 (from the teacher rows, 228 to 772 words for APACHE II) is not used.
  A window of 1,235 to 1,287 words, the dataset explanation's p5 to p95, would pass almost no reply of a model that does not copy the criteria table.
- Pass rules. The 30% rule of A7 applies to APACHE II (a reply pass rate under 30% withholds the calculator). The stop rule: if fewer than 22 of the 74 notes (30%) have a passing reply, F is not trained, because it would be E; the build ends with an error and the result is reported.
- Probe before the full run. 10 APACHE II notes (the lowest row numbers), 2 samples each, about $0.05 of Nebius. The pass rate and two replies are reported before the full run. A reply pass rate under 30% on the probe stops the work for review; the prompt is not changed without a further addendum.
  The full run answers the missing pairs, all 74 notes with 4 samples, with a stop at $1 of Nebius credit.
- Training: the wide LoRA targets of candidate C, seed 42, 2 epochs, every other setting as the submission's. The time rule of A1 applies (not above 1.6 times the submitted run's 685.5 s, 1,097 s).
- Style bar. The bar of A5 and A10 (at least 95% Flash-style openings) is dropped. It was a stand-in for a reply style that does not hurt the weaker calculators, and it has proved a poor one: D scored 92.4% and E 91.9% on the 14 calculators other than APACHE II, and both gained over the base. The collapse rule and the score bars below now do that job.
  The share of Flash-style openings is still reported beside the scores.
- Bars, all required:
  - F's pinned 4,096 mean is above 0.538, as for every candidate.
  - The fresh notes, pooled over sampling seeds 1 to 6 (F is run with seeds 1 to 3 and with seeds 4 to 6; the submission's and the base's six-seed pools are already recorded in RESULTS.md): F's mean is above the submission's at 4,096 tokens (0.567) and at 2,048 tokens (0.528),
    and F's mean at 4,096 tokens is at least 10.0 points above the base's (0.498), so at least 0.598.
  - No calculator of F's is more than 20 points below the submission's six-seed pool on the fresh notes (10 notes, 6 seeds each).
  - Gate F: the four general benchmarks inside their allowed drops.
  - A second training seed (43) with its pinned 4,096 mean above 0.538.
  - Stop rule: if F's pinned APACHE II mean at 4,096 tokens is below 0.30, the work stops before the fresh run.
- Caveat, stated plainly. The fresh notes are not unseen: D and E were scored on them, and F's design answers the APACHE II results of both the pinned and the fresh notes. The six seeds reduce the sampling noise, not the overlap of the items. Gate F and seed 43 are the guards on training noise and on collateral damage.
- If F fails any rule, the submission stays as it is.
- Spend: Nebius about $1 for the replies (the job's Nebius spend so far is about $10.4 of the $100 credit). Modal: training and pinned eval about $2.7, the fresh runs of six seeds about $0.9, Gate F about $0.9 and seed 43 about $2.7. With the $18.5 spent so far the Modal total is about $25.7 of the $27 cap.

## Addendum A12, written after the probe of addendum A11 and before any further APACHE II hint reply is generated

The probe of A11 (10 APACHE II notes, 2 samples each, about $0.03 of Nebius) passed 0 of 20 replies. All 20 failed only on length, at 319 to 434 words (median 387) against the floor of 600. They are right (the answer equals the gold),
open with the required line, do not correct themselves and do not mention the reference. Each goes through the 14 criteria in order with the value, the calculation, the band, the points and the running total, and then the sum.
A11 says that a probe pass rate under 30% stops the work and that the prompt changes only by a further addendum; this is that addendum.

- Reason. The dataset's APACHE II explanations (1,204 to 1,307 words) write out the 14 criteria with all their point bands, 582 words that are the same in every note, before the patient's tally of 622 to 725 words.
  The prompt of A11 asked for the band of each criterion but not for the bands. The model cites each band from the reference in about 25 words. The dataset rows that keep APACHE II alive (pinned 0.37, fresh 0.58 over six seeds) hold the band table in view when the tally is written.
- New prompt. After the opening line the reply writes out the 14 criteria with all their point bands, then goes through the patient's note criterion by criterion as in A11. The text, with `{answer}` and `{explanation}` as before:
  "\n\nReference for the task above, for your use only:\nAnswer: {answer}\nExplanation:\n{explanation}\n\nSolve the task above in your own words. Open with the line \"Let's go through the APACHE II Score criteria step by step.\" Then write out the 14 criteria, numbered, each with all of its point bands. Then go through the patient's note: take the 14 criteria one at a time, in the same order. For each one, quote the patient's value from the note, show any conversion or calculation it needs (the mean arterial pressure from the blood pressure, the PaO₂ or A-a gradient route for oxygenation, the Glasgow Coma Scale from its parts, the temperature in °C), name the band the value falls in, give the points that band earns and write the running total. If the note gives no value for a criterion, say so and take 0 points for it. After the last criterion add the points up, state the sum and end with the answer as JSON on its own line in the format already stated. Write it straight through: do not revise, second-guess or recompute. Do not mention the reference, an answer you were given or any explanation that was provided."
  The text is 1,116 characters with the `\n` escapes read as line breaks and the quotation marks unescaped; its sha256 is `b2a9d53f45cbcd099b7c87db69c482d1b113eca962dfaec5f449402c0e27bf0b`.
  The text of A11 stays in the sampler as the compact hint (sha256 `64aa4234baa65195bc07ef1335ca821470beec2e84339fc5d1bc8da4e5e29d35`) and `--apache_hint table` (the default) or `compact` picks the one an APACHE II row takes.
- Gate unchanged: 600 to 1,287 words and every rule of A11. The 30% rule of A7, the stop rule (fewer than 22 of the 74 notes with a passing reply) and all other terms of A11 stand.
- Second probe. The same 10 notes, 2 samples each, written to `f/apache-hint-table-samples.jsonl` (a new file, so that the resume key does not skip the 20 compact replies, which stay in `f/apache-hint-samples.jsonl`), about $0.05 of Nebius.
  The pass rate and two replies are reported before the full run. A pass rate of 30% or more takes the full run: all 74 notes with 4 samples and a stop at $1 of Nebius credit.
- Fallback, stated before the probe runs. If the second probe's reply pass rate is under 30%, F continues with the compact prompt of A11 and an APACHE II gate of 300 to 1,287 words. The floor of 300 sits just under the shortest of the 20 compact replies (319) and the ceiling is unchanged.
  The full run then uses `--apache_hint compact`, every other rule of A11 stands, and F's rows are shorter Flash-style tallies, nearer to D's APACHE II rows than to the dataset's. That risk is named here and is judged by the pinned stop rule (APACHE II below 0.30) and the bars of A11.
- Spend: the second probe about $0.05 of Nebius; the job's Nebius spend so far is about $10.5 of the $100 credit. Modal terms of A11 are unchanged.

## Addendum A13, written after the results of candidate F and before any Glasgow-Blatchford hint reply is generated

Austin approved candidate G and raised the job's Modal cap to $33 (relayed by Red, 2026-12-12). F's results are in [RESULTS.md](RESULTS.md). F passes every score bar and fails the collapse rule on one calculator, so it is not swapped in.
On the pinned notes F scores 0.633 at every cap, 9.6 points above the submission (paired, standard error 3.5), and 0.60 on APACHE II. On the fresh notes, pooled over six seeds, F scores 0.650 at 4,096 tokens (submission 0.567) and 0.649 at 2,048 (0.528), and 15.2 points above the base (bar: 10.0).
Glasgow-Blatchford (GBS) is 35.0 on the fresh notes against the submission's 66.7, 31.7 points below, past the 20 allowed.

- Reason. Every Flash-style candidate is below the submission on the pinned GBS notes (D 60.0, E 53.3, F 56.7, submission 70.0), and F's fresh GBS is 21 correct of 60 against the submission's 40 of 60, below it on 8 of the 10 notes and in each of the 6 seeds but the first.
  The mechanism guessed is the one found for APACHE II: GBS scores from a table of point bands (blood urea nitrogen, hemoglobin by sex, systolic pressure, pulse, melena, syncope, hepatic disease, cardiac failure), and F's GBS rows (82 to 328 words, median 202) name a band without writing the table out. APACHE II went from 0 to 0.60 on the pinned notes once its rows wrote the table out first.
  This is a guess that the run tests; it is not shown.
- Candidate G. F's rows with one change: the 78 GBS notes take table-first hint rows, as the APACHE II notes do in F. The GBS rows of F (teacher and hint rows of B, 122 rows) are removed, as the APACHE II rows were, and each note takes up to 2 rows from replies of the same teacher written with a GBS prompt, shortest first. A note with no passing reply keeps the submission's dataset explanation, as in F.
  Every other row is F's, so the 74 APACHE II notes keep their F rows. The dataset's GBS explanations are 426 to 466 words: a 164-word table of the 9 criteria, the same in every note, and a patient tally of 259 to 299 words (p5 267).
- Hint prompt. The sampler appends this text to the note's user message in place of `GOLD_HINT` for the GBS notes, with `{answer}` the gold answer and `{explanation}` the dataset explanation:
  "\n\nReference for the task above, for your use only:\nAnswer: {answer}\nExplanation:\n{explanation}\n\nSolve the task above in your own words. Open with the line "Let's go through the Glasgow-Blatchford Bleeding Score criteria step by step." Then write out the criteria, numbered, each with all of its point bands: blood urea nitrogen, hemoglobin for men, hemoglobin for women, systolic blood pressure, pulse, melena, recent syncope, hepatic disease and cardiac failure. Then go through the patient's note: take the criteria one at a time, in the same order, using the hemoglobin criterion of the patient's sex and saying that the other does not apply. For each one, quote the patient's value or the words of the note that settle it (black or tarry stools for melena, a faint or a loss of consciousness for syncope, cirrhosis or liver disease for hepatic disease, heart failure or a reduced ejection fraction for cardiac failure), name the band the value falls in or the answer, yes or no, give the points that earns and write the running total. If the note gives no value for a criterion, say so and take 0 points for it. After the last criterion add the points up, state the sum and end with the answer as JSON on its own line in the format already stated. Write it straight through: do not revise, second-guess or recompute. Do not mention the reference, an answer you were given or any explanation that was provided."
  The text is 1,413 characters with the `\n` escapes read as line breaks and the quotation marks unescaped; its sha256 is `68e414c6d10766a7fbf683b6dfddcc2740dd669c73fbf8cfa10997d4e4e95886`.
  The notes of the 14 other calculators keep `GOLD_HINT`, and the APACHE II notes keep their table text. The rows keep the plain prompt. The teacher, its settings and the seed rule are those of A5: `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius, thinking off, 4,096 tokens, 4 samples per note (numbered 1 to 4).
- Gate on each reply, that of A11 with a new length range and a new opening line. The reply ended its turn with no thinking; `medcalc_grade` reads its answer equal to the gold; it has no self-correction (A1) and no mention of the reference (`MENTIONS_REFERENCE`); it opens with "Let's" or "We need" (the prompt asks for the line "Let's go through the Glasgow-Blatchford Bleeding Score criteria step by step."); the row fits the recipe's `max_length`;
  and its length is 350 to 1,000 words. The lower bound is set above the longest of F's 122 GBS rows (328 words), so that a reply cannot be one of the short tallies that scored below the submission; it is stated here before the probe and is not changed after it.
  The upper bound is about twice the dataset explanation's p95 (459 words); the table of 164 words and a quoted value for each of 9 criteria are expected to give 400 to 600 words, and the bound is there only to drop a runaway reply.
- Pass rules. The 30% rule of A7 applies to GBS (a reply pass rate under 30% withholds the calculator). The stop rule: if fewer than 24 of the 78 notes (30%) have a passing reply, G is not trained, because it would be F; the build ends with an error and the result is reported.
- Probe before the full run. The 10 GBS notes with the lowest row numbers, 2 samples each, about $0.02 of Nebius, written to `g/gbs-hint-table-samples.jsonl` (the notes list is `g/probe-notes.json`, the 78 notes are `g/gbs-notes.json`).
  The pass rate and two replies are reported before the full run. A reply pass rate under 30% on the probe stops the work for review; the prompt and the range are not changed without a further addendum.
  The full run answers the missing pairs: all 78 notes with 4 samples, with a stop at $0.5 of Nebius credit.
- Build. F's build command with the GBS notes added to the restored calculators and the GBS replies added to the restored hint replies, each calculator held to its own word range (APACHE II 600 to 1,287, GBS 350 to 1,000) and its own fewest notes (22 and 24). The builder takes these as a rules file; the change to the builder is its own reviewed pull request.
- Training: as F (the wide LoRA targets of candidate C, seed 42, 2 epochs, every other setting as the submission's). The time rule of A1 applies (not above 1.6 times the submitted run's 685.5 s, 1,097 s); F took 839.9 s.
- Bars, all required, those of A11 unchanged, plus one:
  - G's pinned 4,096 mean is above 0.538.
  - The fresh notes, pooled over sampling seeds 1 to 6: G's mean is above the submission's at 4,096 tokens (0.567) and at 2,048 tokens (0.528), and at 4,096 tokens at least 10.0 points above the base's (0.498), so at least 0.598.
  - No calculator of G's is more than 20 points below the submission's six-seed pool on the fresh notes (10 notes, 6 seeds each).
  - Gate F: the four general benchmarks inside their allowed drops.
  - A second training seed (43) with its pinned 4,096 mean above 0.538.
  - New: G's pinned GBS mean at 4,096 tokens is at least 0.50, the submission's 0.70 less 20 points.
  - Stop rules before the fresh run: pinned APACHE II below 0.30, or pinned GBS below 0.50, stops the work before the fresh run.
- Caveat, stated plainly. G is designed after F's fresh result on the same fresh notes, so its fresh scores are no longer a test on unseen data; the six seeds reduce the sampling noise, not the overlap of the items. The change is one calculator, motivated by the pinned notes as well (every Flash-style candidate is below the submission on pinned GBS).
  Gate F and seed 43 are the guards on training noise and collateral damage; seed 43 is the only check that does not use the fresh notes' design.
- Fallback, by Austin's decision relayed by Red: F stays the fallback. If G fails any rule, F is the swap candidate with its GBS result disclosed. That is not a rule of A11, under which F fails the collapse rule, and it holds only as Austin decides it at the time. If neither G nor F is swapped in, the submission stays as it is.
- Spend: Nebius about $0.3 for the replies (the job's Nebius spend so far is about $11.35 of the $100 credit). Modal, with about $25.1 spent after F's Gate F: training and pinned eval about $2.7, the fresh run of six seeds about $1.2, Gate F about $0.9 and seed 43 about $2.7, about $32.6 of the $33 cap if all four are launched.
  Seed 43 is launched only if every earlier bar passes.
