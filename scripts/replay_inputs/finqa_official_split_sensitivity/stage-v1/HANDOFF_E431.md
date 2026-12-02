# E431 official-test sensitivity handoff

E431 is a fixed readout of an immutable FinQA official-test source after source qualification. The original E429 independent transfer role missed both registered floors. E431 reports a descriptive entire official split and a separately predefined exploratory source-disjoint subset.

## Blind scorer

Use Python 3.11, NumPy and PyTorch. The source archive contains the byte-identical E424, E426 and E428 model/selection source ancestors. It contains no native rows, numeric features, checkpoints, rankings or owner targets. The three exact immutable parent selection SHA-256s, E429 source receipt, E431 token and BM25 receipt pins are defined in `PROSPECTIVE_E431.md` and checked by the scorer.

```text
OPENBLAS_NUM_THREADS=1 python rank_e431.py --stage-sha256 STAGE
  --e424-selection-dir E424_SELECTION --e428-selection-dir E428_SELECTION
  --e426-selection E426_SELECTION_FILE
  --test-bundle E419_BLIND_TEST --encoding-sha256 EXACT_ENCODING_RECEIPT_SHA256
  --lexical-dir EXACT_BLIND_BM25 --device cpu --output FRESH_ABSOLUTE_RANK_DIR
```

The E424 selection directory permits its intact original archive or the authorized exact five true state files and original selection receipt. The E428 selection must contain its 15 exact weight files and selected state. A tuning stop or state bit mismatch closes ranking before test ingress. The E426 input is its original safe selection JSON containing the frozen three coefficients. Score construction uses no optimizer or held analysis. Protect each selection and checkpoint subdirectory with mode 0700 and all state files with mode 0600.

The E419 bundle is an exact mode-0700 directory with `token-receipt.safe.json`, `tokens.private.npz`, `encoding.safe.json` and `features.private.npz`. It has role `official-test`, token study `kam-finqa-frozen-e5-test-input-e431-v1`, and the unchanged E419 native encoding study. The two exact source bindings are the E429 safe receipt and original blind wire. Feature files are owner mode 0600. Bind the actual E419 test encoder receipt at the command line; its generated repeat, padding and input distinction gates must pass.

The exact lexical directory contains `lexical.safe.json` and mode-0600 `lexical-rank.private.npz`. Receipt study is `e431-finqa-official-test-bm25-blind-v1`, role official-test. Its existing E424 numeric interface supplies scores FP64 `[1,35862]`, ranks int32 `[1,35862]` and int64 candidate indptr `[1148]`. All lexical ranks are checked before consumption. Source strings and owner keys are not accepted.

Portable CPU inference uses the frozen FP32 E424 model and original B32 scoring operations. The alternative `--device cuda` validates the full E428 fit runtime stamp, including exact software and NVIDIA device. In either mode, E424 true and E428 NLL state bits must agree for every seed. Their independently produced score vectors then must agree bitwise for all candidate occurrences. CPU comparison remains within the CPU run. The producer makes no comparison across backends. The E426 and BM25 arms are FP64 in both modes.

The scorer prints the exact `rank.safe.json` digest. Output `ranking.private.npz` has `scores` FP64 and `ranked_ordinals` int32 each `[23,35862]`, and `candidate_indptr` int64 `[1148]`. The 21 frozen/learned FP32 score vectors are promoted losslessly. Only BM25 and the blend originate in FP64. Ordinal ties follow original source order. The exact ordered axes are `frozen_cosine`, `bm25`, `supervised_blend` with seed 0, then `e424_true`, `e428_nll`, `e428_genuine` and `e428_background`, each seed-major in the original five E424 seeds. Each receipt axis records arm, seed and native score dtype.

## Owner grade

Only use an exact, completed blind rank receipt. The original E429 owner projection is separate from the score producer.

```text
OPENBLAS_NUM_THREADS=1 python grade_e431.py --stage-sha256 STAGE
  --rank-dir RANK_DIR --rank-sha256 RANK_RECEIPT_SHA256
  --encoding-sha256 EXACT_ENCODING_RECEIPT_SHA256
  --projection E429_OWNER_PROJECTION --output FRESH_ABSOLUTE_OWNER_AGGREGATE
```

Optional `--rank-job-id` and `--grade-job-id` are decimal Slurm receipts. Locally run stages have null job IDs. Private grade verifies the whole rank wire and same-backend baseline parity a second time before reading target material. Only E429 address ordinals, group validation and exact exposure membership enter from owner custody. Its author program/answer key is outside the interface.

The aggregate reports all E424 ordinary and strict twin retrieval metrics, stable tie census, six fixed paired contrasts, report-cluster and crossed-seed uncertainty, and the separate full and unseen roles. Exact counts are full 1,147 questions, 35,862 candidates, 278 original report groups, 273 conservative exposure components, and 167 twins across 136 original native groups. The exploratory known-disjoint role has 109 questions across 36 exposure components and 19 twins across 16; it remains below E429’s required floors. The 85/31 stricter original-train subset is count-only. No E431 outcome promotes any source to independent transfer or revises an E428 decision.

## Generated qualification

`python fixture_e431.py` checks 23 score axes, reduced five-file E424 selection verification, exact state and score replay, lossless FP32 promotion, selected-fit-before-input ingress, rejected key files, two exact original memberships, stable score order, and an independently known full-versus-unseen effect on generated examples.
