# ContractNLI fixed-feature ranking fit and blind evaluation

Authenticate the frozen source model, feature and lexical receipts for each role. All files enter through owner-only exact directories. A blind numeric bundle holds the four E419 files. A lexical directory holds `lexical.private.npz` and `lexical-receipt.safe.json`. Fit and tuning each get a separate label directory with the exact shared `train-source.safe.json`, `train-verifier.safe.json`, and its own `fit-supports.private.jsonl` or `tuning-supports.private.jsonl`. The score process has no label-directory option. Both official evaluation source and verifier commitments are compiled into the ranker.

Run `python3.11 -B fixture_e430.py` with NumPy and PyTorch. For an authorized physical GPU canary pass `--device cuda`. The generated comparator tests exact replay of all fitted states and score arrays, a negative checkpoint test and exact query-blind repeated scores.

    python3.11 -B contract_stage_e430.py fit --stage-sha256 STAGE --device cuda --output FIT_OUTPUT \
      --fit-bundle FIT_NUMERIC --fit-token-pin FIT_TOKEN --fit-encoding-pin FIT_E5 \
      --fit-lexical FIT_LEXICAL --fit-lexical-pin FIT_LEXICAL_PIN --fit-labels FIT_LABELS --fit-labels-pin TRAIN_SOURCE_PIN \
      --tuning-bundle TUNING_NUMERIC --tuning-token-pin TUNING_TOKEN --tuning-encoding-pin TUNING_E5 \
      --tuning-lexical TUNING_LEXICAL --tuning-lexical-pin TUNING_LEXICAL_PIN --tuning-labels TUNING_LABELS \
      --tuning-labels-pin TRAIN_SOURCE_PIN

    python3.11 -B contract_stage_e430.py rank --stage-sha256 STAGE --device cuda --output RANK_OUTPUT \
      --role official-test --selection-dir FIT_OUTPUT --selection-sha256 EXACT_FIT_PIN \
      --held-bundle BLIND_NUMERIC --held-token-pin HELD_TOKEN --held-encoding-pin HELD_E5 \
      --held-lexical HELD_LEXICAL --held-lexical-pin HELD_LEXICAL_PIN

The legal role names for the second command are `official-development` and `official-test`. The `--device cpu` mode records a separate portable runtime. The fit selector authenticates both training roles and requires the full 3,530 native Entailment queries. The score process authenticates all 15 checkpoint arrays before opening either held feature bundle. Both commands print a completed immutable output digest.

All dense methods receive the fixed E5 checkpoint and identical original candidates. BM25 uses original target text. Hybrid learns the original list loss with a three-parameter nonnegative convex blend and train-only template-position log odds. Ranking payload uses FP64 in a common archive to preserve both the original FP32 GPU outputs and FP64 lexical scores. It carries no text, document identities or model weights. Original ordinal breaks score ties.
