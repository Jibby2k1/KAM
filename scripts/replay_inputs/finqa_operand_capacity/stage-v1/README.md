# E434 · FinQA fixed-row operand intervention capacity

The [frozen prospect](PROSPECTIVE_E434.md) registers the source test and the exact minimum of 80 matched cases across 45 conservative E429 components. The optional table/prose balance gate is reported separately. This source archive contains independently generated tests and no native rows or model inputs.

## Generated replay

Use Python 3.11 with NumPy, Tokenizers, SymPy and tqdm. The official evaluator is an external pinned software artifact. The script validates its complete SHA-256 and its published Git blob digest before executing it. The Llama3 tokenizer and its template config are also full-file pinned.

```bash
shasum -a 256 -c E434_STAGE.sha256
python -B fixture_e434.py \
  --author-code /absolute/FinQA/evaluate.py \
  --tokenizer /absolute/llama/tokenizer.json \
  --tokenizer-config /absolute/llama/tokenizer_config.json
```

The resulting safe JSON must match `GENERATED_E434.safe.json`. The generated fixture exercises all four operations, exact rational five-place rounding, table/prose slots, grouped numbers and signs, currency and percentages, duplicate and collision rejections, divide-by-zero, BPE stability and the exact capacity gate. The positive fixture is synthetic and verifies the separate output custody.

## Owner-local source capacity

Run this against the exact E429 projection containing its immutable safe receipt and owner-private blind, grouping, exposure and program/evidence files. The stage pin is the SHA-256 of `E434_STAGE.sha256`.

```bash
python -B qualify_e434.py \
  --stage-sha256 "$E434_STAGE_PIN" \
  --projection /absolute/owner/e429-projection \
  --author-code /absolute/FinQA/evaluate.py \
  --tokenizer /absolute/llama/tokenizer.json \
  --tokenizer-config /absolute/llama/tokenizer_config.json \
  --output /absolute/owner/e434-capacity-v1
```

This default produces only `qualification.safe.json` and prints its SHA-256. The owner joins the locked neutral surfaces to the exact program and support key and reconstructs the parent source table before calculating anything. Eligibility uses the existing single-operation author grammar and the original result's exact five-decimal value. Surface binding recognizes signed ASCII integers and decimals, comma groups, common currency symbols and percent notation. Scientific, leading-decimal, compatibility and accounting variants are collision screens and do not gain editable status. This is a conservative lexical-identity check. Equivalence expressed in words or implied by units falls outside it.

The two-per-component limit applies in original publisher order under E429's conservative transitive exposure grouping. The 109 locked report-separated questions remain a count-only sensitivity. They occupy 36 components, so the registered cap permits at most 72 matched pairs there even before any operand checks. This does not promote E429's missed report-separation result or change the E431 benchmark denominator.

Only when both main floors pass, an optional `--blinding-key /absolute/owner/nonce` can create a role-separated private reader packet in a fresh output directory. The independently created 32-byte nonce is an owner-only regular file with mode 0600. The two files are physically separate.

- `inference-private/reader.jsonl` contains only a blinded ID and exact integer input token array, sorted by its blinded ID.
- `owner-private/grounding-and-role-key.jsonl` contains one matching row per view. It binds the source row ordinal, opaque case/component, role, visible source ordinals, selected slot, token/byte/character edit coordinates and exact lexical change, with the changed or unchanged reference program and five-decimal rational result. It stays owner-local. These coordinates allow separate future reconstruction of visible grounding.

No decoder, prediction array, model checkpoint or scorer is an input to this stage. A qualified capacity does not establish that a reader follows the operand, and every native reader run needs its own sealed score protocol.
