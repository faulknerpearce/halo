# Replay manifests of the submitted model

The two manifests the replay builders wrote for the 1,500 replay rows the submitted adapter trained on, copied unchanged from the run's folder `qwen-replay/replay-r1/` on the `halo-runs` Modal volume. The replay figures in the rows card come from them.

- `prompts/manifest.json`, written by `scripts/before_training/replay/build_replay_prompts.py`: the 2,000 prompts drawn (sha256 `4755fa71…`), draw seed 20261211, and per source its Hub repository, config, split, revision and licence, the candidates, the drops by reason, the prompts that passed and the number drawn. It also counts the benchmark items the prompts were checked against: IFEval 541, the GSM8K test split 1,319, GPQA extended 546 and BFCL simple and multiple 600, with 588 BFCL function names.
- `rows/manifest.json`, written by `scripts/before_training/replay/build_replay_rows.py`: the 1,500 rows kept (sha256 `5de7da1e…`, 1,221,354 tokens) from `Qwen/Qwen3.5-9B`'s replies, and per source the replies, the drops by reason, the replies that passed, the number chosen and their tokens.
