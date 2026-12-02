# E466 · Owner materializer for the 772 unused original-training MASH-QA twins

The exact E461 receipt authenticates 772 pure original `_train` components that E450 did not use for fit or tuning. This source-only stage fixes their same-inventory original question endpoints and produces three separate custody scopes.

- The blind text carrier `blind/reader.private.json` has one verbatim question and the complete, ordered original sentence inventory for each of 1,544 opaque rows. Row identifiers are endpoint-only and play no part in tokenization or inference. There is no explicit twin grouping or adjacency contract.
- The separate `owner-private/` tree holds `role-labels.private.jsonl`, `role-twins.private.json`, `role-strata.private.json` and their support receipt. A twin key row gives `inventory`, `twin`, `component`, `question_ordinals` and `candidate_width`. `question_ordinals` follows E461 canonical orientation and may be nonadjacent or decreasing. Join by each explicit ordinal after blind predictions seal. An E451 grader that requires consecutive `2i,2i+1` rows needs a separate owner-side adapter.
- The separate numeric token process outputs only `tokens.private.npz` and `token-receipt.safe.json`. Its unchanged E419 ABI is `query_sequence_indptr`, `query_tokens`, `query_reference`, `candidate_sequence_indptr`, `candidate_tokens`, `candidate_reference`, `candidate_kind`, `candidate_indptr`. No sibling, component, support field or opaque document identifier is supplied to E419. The token receipt records the exact role `unused-train-assessment`. This role is the original author's training release and has no publisher official test interpretation.

`materialization.safe.json` commits to exact total counts and fields, source ancestry, E461 geometry, candidate width bounds and both blind and owner artifact digests. Conditions 597 canonical position-matchable, 674 any-pair position-matchable, 231 union≤5 and 501 both supports≤5 are strata only. They never remove a twin. Candidate occurrence counts and tokenizer lengths are computed during the authorized owner run. The owner may reproduce E461 by the previous protocol before E466. E466 trusts the exact E461 historical full-role graph seal and does not decode held source files again.

## Source replay and generated verification

Use Python 3.11 or newer with NumPy and tokenizers and the intact authenticated E461/E450 house layout containing the exact parent stages. The fixture uses generated source only plus the immutable public E5 tokenizer file, and runs the exact E419 token ingress functions without model or runtime initialization. There is no remote command in the stage. `sha256sum -c` and `shasum -a 256 -c` both support this manifest syntax.

```sh
shasum -a 256 -c E466_STAGE.sha256
python3 -B fixture_e466.py --parents "$KAM_SCRATCH" --tokenizer "$E5_TOKENIZER" \
  | cmp - GENERATED_E466.safe.json
```

## Owner-only execution after authorization

Use absolute canonical paths, the E461 receipt and private ledgers in the owner E461 projection, and the exact E450 safe handoff and nonce. The source stage uses the original raw `_train` member, via the immutable E443 ZIP file and the E448 receipts. Each output directory must be fresh. The commands print the respective safe receipt SHA-256 only. Sidecars default to mode 0600 inside the private owner output tree.

```sh
python3 -B materialize_e466.py --stage-sha256 "$E466_STAGE_SHA" \
  --parents "$KAM_SCRATCH" --archive "$EXACT_AUTHOR_ZIP" \
  --e448-graph "$KAM_SCRATCH/mashqa_file_roles_e448_v2/owner-audit-v2/source-before-annotation.safe.json" \
  --e448-capacity "$KAM_SCRATCH/mashqa_file_roles_e448_v2/owner-audit-v2/capacity.safe.json" \
  --e450-handoff "$OWNER_E450_HANDOFF" --e450-nonce "$OWNER_E450_NONCE" \
  --e461-receipt "$OWNER_E461/projection.safe.json" \
  --e461-membership "$OWNER_E461/owner-private/pure-train-members.private.jsonl" \
  --e461-schedule "$OWNER_E461/owner-private/assessment-twins.private.jsonl" \
  --output "$OWNER_E466"

python3 -B tokenize_e466.py --stage-sha256 "$E466_STAGE_SHA" \
  --materialization "$OWNER_E466/materialization.safe.json" \
  --materialization-sha256 "$E466_MATERIALIZATION_SHA" \
  --blind "$OWNER_E466/blind/reader.private.json" \
  --tokenizer "$E5_TOKENIZER" --output "$OWNER_E466_TOKENS"
```

The token command can run in isolation from the source tree, with the copied exact E437 token source included in this package. If a numeric handoff is separately authorized, provide the E419 encoder with only the NPZ and its token receipt and pass the printed token receipt SHA through the unchanged E419 ingress. Keep raw text, archived data, E461 ledgers, E466 owner sidecars, nonce and source opening controls in owner custody.
