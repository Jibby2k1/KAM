# E592 · Owner-local nomination for the original-mask relay

This CPU grading source consumes the completed E586 compact nomination seal and original E587 64-family source. It preserves the E585 nomination criterion and exact lexicographic tie convention. The owner key stays in local custody. This package includes no prompts, label keys, model, score inputs or assessment artifacts.

Version 1 stopped at technical receipt validation before key access. Version 2 respects E586's effective CUDA cap, the smaller of the device limit and the registered ceiling. Both the technical peak and final score peak must stay within the effective cap. The original protocol bytes and scientific selection are unchanged.

## Generated replay

Use Python 3.11 and NumPy with the exact source directories below.

```sh
shasum -a 256 -c E592_STAGE.sha256
python3 -B fixture_e592.py --e586-stage "$EXACT_E586_STAGE" --e587-stage "$EXACT_E587_STAGE" \
  | cmp - generated.safe.json
```

The generated fixture authenticates a fabricated complete E586 score bundle and original-shaped worker role, checks all twelve logged slots and independently reproduces the renderer's balance draw. It covers exact M/H/I contrasts, a site tie, stock 47 versus the minimum 48, no eligible site, and bad late-array and dose seals before key access. It also tests a reshuffled label with restored artifact digests.

## Custodian-only local execution

The E586 source manifest SHA-256 is `5efca4880b24bcb86fa6adcb0aad0e2196da695d5aea5da804b3e5876bb34084`. The E587 source manifest SHA-256 is `679358e5b9fef83dd9be34a5a3e31002d791a31d864db09b35c2df775a78e952`. Supply the same exact E579 or E590 prior-positive aggregate used by E586. Reuse the exact E587 worker role and local, separate E587 owner role. The E586 score directory has the originally sealed score/technical metadata, stock baseline, and exactly the eligible site NPZ files. Require canonical absolute paths, owner-only compact input permissions and a new aggregate path under an owner-only directory.

```sh
python3 -B grade_e592.py --stage-sha256 "$E592_STAGE_PIN" \
  --e586-stage "$EXACT_E586_STAGE" --e587-stage "$EXACT_E587_STAGE" \
  --scores "$E586_COMPACT_SCORES" --score-sha256 "$E586_SCORE_PIN" \
  --technical-sha256 "$E586_TECH_PIN" \
  --worker "$LOCAL_E587_WORKER" --worker-receipt-sha256 "$E587_WORKER_PIN" --prompt-sha256 "$E587_PROMPT_PIN" \
  --owner "$LOCAL_E587_OWNER" --owner-receipt-sha256 "$E587_OWNER_PIN" \
  --prior-grade "$EXACT_PRIOR_RELAY_AGGREGATE" --prior-grade-sha256 "$PRIOR_RELAY_GRADE_PIN" \
  --output "$FRESH_NOMINATION_GRADE"
```

Only the digest of the completed aggregate is printed. All score bundles, blind source rows and local owner inputs remain custody-restricted. The prediction inputs are authenticated in full before loading the local owner directory. Full-vocabulary top IDs and logsumexp are the original compact E586 statistics. The grader checks what is decidable from the menu and sealed normalizer and relies on the authenticated original worker for values outside that menu.

The output study is `kam-e592-e585-owner-nomination-grade-v1`, role `nomination`, and complete grade status `nomination-grade-complete`. Its decision status is `site-selected`, `stock-floor-stop` or `no-eligible-site`. All twelve dispositions appear under `sites`. Exact selection advantages are rational strings. Stock, effect estimates and donor-follow counts are exploratory on this historical cohort. The separate fresh confirmation needs independent authorization and its own locked scope. [Frozen nomination protocol](PROSPECTIVE_E592.md)
