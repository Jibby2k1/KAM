# E461 · Exact original-training membership projection

The projector inputs are the immutable author ZIP, authenticated E448 source graph and capacity, the exact E450 handoff and its owner nonce, and two E459 safe receipts. It first reproduces the authenticated full graph using the label-free source projector and compares every public role and association counter. It parses only original `_train` native annotations. Next it recovers all full-graph pure original-train groups and independently reproduces the earlier E450 fit and tuning selected-source bytes and support ledgers. No output is minted until both checks pass. Results are two private HMAC-addressed ledgers and one count-only receipt. Neither ledger contains strings from the corpus, original IDs, or positive support ordinals. Original `_val` and `_test` truth fields stay sealed throughout.

The pure-train membership ledger records `component`, existing `role` and the list of opaque `members`. The 772-row unused assessment schedule records owner-only `component`, `inventory`, `twin`, `endpoints`, `candidate_width`, `support_union_size`, `endpoint_support_widths`, `canonical_position_match` and `any_strict_pair_position_match`. Roles are `fit`, `tuning`, `unused-strict` and `unused-other`; they are exactly 2,533, 383, 772 and 598 pure components. E450 role names stay fixed. Both handles and original train ledger links use the previously pinned owner nonce. A later authorized reader can deterministically reconstruct native ordinal identities from the original `_train`, authenticate the HMAC schedule, and separately materialize labels. No learner, score, native model data or GPU access occurs here.

## Owner replay

Use the current sibling scratch tree with the intact exact E450 source and earlier safe receipts. All input flags must be absolute paths and the output must be fresh in the resolved owner tree. Use Python 3.11 with NumPy. The fixture uses generated source records only.

```sh
python3.11 -B fixture_e461.py
STAGE_SHA=$(shasum -a 256 E461_STAGE.sha256 | cut -d ' ' -f 1)
python3.11 -B project_e461.py --stage-sha256 "$STAGE_SHA" \
  --archive "$EXACT_ZIP" \
  --e448-graph "$ROOT/mashqa_file_roles_e448_v2/owner-audit-v2/source-before-annotation.safe.json" \
  --e448-capacity "$ROOT/mashqa_file_roles_e448_v2/owner-audit-v2/capacity.safe.json" \
  --e450-handoff "$OWNER_E450/handoff.safe.json" --e450-nonce "$OWNER_NONCE" \
  --e459-census "$ROOT/mashqa_unused_train_census_e459/owner-census-v2/census.safe.json" \
  --e459-refined "$ROOT/mashqa_unused_train_census_e459/exact-reconciled-count.safe.json" \
  --output "$OWNER_OUTPUT"
```

A successful owner run prints only the safe `projection.safe.json` SHA. Private files reside under `owner-private`. Prospective scope and previously acknowledged paper counts and source-identity limits remain in `PROSPECTIVE_E461.md`.
