# E425 · FinQA evidence delivery qualification

[Prospective protocol](PROSPECTIVE_E425.md) records the source roles, matching rule and fixed cohort floors. The stage runs on one CPU and reads no model checkpoint, program, answer or prediction. The local artifact covers generated checks only. The production census must run where the already authorized artifacts are in custody.

## Reproduce the generated checks

Use Python 3.11 or later with NumPy, Tokenizers and Jinja2. The generated receipt was produced with NumPy 2.4.6, Tokenizers 0.22.2 and Jinja2 3.1.6 against the pinned local tokenizer and original chat-template configuration.

```bash
shasum -a 256 -c E425_STAGE.sha256
python -B fixture_e425.py --tokenizer /absolute/model/tokenizer.json \
  --tokenizer-config /absolute/model/tokenizer_config.json
```

Compare the printed JSON to `GENERATED_FIXTURE.safe.json`. The source-stage hash is the SHA-256 of `E425_STAGE.sha256` itself.

## Owner command after rank closes

For a count-only receipt, use the exact authorized E424 selection and fully sealed blind rank receipts and the first official-development projection. Set each indicated hash from an independent receipt, including the stage manifest hash reported by the actual E424 rank. The CAS feature bindings plus custody and hashes are checked before the address join. All roles share one immutable candidate inventory.

```bash
python -B /absolute/E425/qualify_e425.py \
  --stage-sha256 "$E425_STAGE_PIN" \
  --e424-stage-sha256 "$E424_STAGE_PIN" \
  --projection /absolute/owner/finqa-dev-projection \
  --rank-receipt /absolute/owner/e424-rank/rank.safe.json \
  --rank-sha256 "$E424_RANK_RECEIPT_PIN" \
  --rank-data /absolute/owner/e424-rank/ranking.private.npz \
  --selection /absolute/owner/e424-fit/selection.safe.json \
  --selection-sha256 "$E424_SELECTION_PIN" \
  --tokenizer /absolute/model/tokenizer.json \
  --tokenizer-config /absolute/model/tokenizer_config.json \
  --output /absolute/owner/finqa-e425-qualification-v1
```

The output directory must be fresh. The only printed result is the receipt SHA-256, or a fixed failure code. Authentic source that falls below either fixed floor produces `qualification.safe.json` with a cohort stop and no reader wire. Missing, corrupted or unauthorized inputs fail separately before releasing a cohort receipt. Width summaries count endpoint input widths, so each paired oracle and sham shares the same length. The next stage must independently set its completion reserve, context limit and runtime admission.

For optional positive-cohort delivery, pass `--blinding-key /absolute/owner/private-key` to a fresh output path. The key must consist of independently generated 32 random bytes in an owner-only mode-0600 regular file. Retain the original key for exact owner-local replay. The program only reads it after both floors pass.

- `inference-private/paired-reader.jsonl` contains only opaque `id` and `input_ids` in keyed order. It is the paired reader traffic for authorized execution.
- `inference-private/same-width-factual.jsonl` contains the optional analogous control views only where exact factual parity holds. Its size can be zero.
- `owner-schedule-private/role-join.jsonl` maps opaque IDs to a private endpoint/twin, report component, publisher row ordinal, rival ordinal, role and visible slot ordinals. It also binds the original cosine ordinals, changed slot and character/byte/token spans plus whole prompt commitments. This file stays with the owner and contains no prompt or candidate surface.
- `qualification.safe.json` contains counts and aggregate input/output commitments. No private wire or sidecar leaves authorized custody.

The intervention criterion screens exact visible duplication, including typed row labels and numeric aliases. It leaves equivalence through paraphrase, differently expressed quantities and broader semantics unresolved.

## Native capacity result

The authenticated 123 structural twins contain 65 pairs where frozen cosine already recovers both endpoints, 26 where it recovers one, and 32 where both endpoints still need an edit. The last count alone caps eligible pairs below the fixed floor of 40. Exact slot, visible-value and tokenizer checks admit zero pairs. The qualification stops before emitting inference data or opening any program or answer key. [Aggregate qualification receipt](qualification.safe.json) · [Frozen ranking result](../finqa_ranked_evidence/README.md)
