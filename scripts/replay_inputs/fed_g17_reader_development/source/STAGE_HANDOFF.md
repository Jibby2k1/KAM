# E197 staged Federal Reserve G.17 cutoff reader

The offline development materializer admitted all 96 frozen E194 addresses and 384 views. All views fit the fixed width 384 bucket. The exact registered Llama tokenizer produces four distinct continuation tokens for every prompt. Six same-release/reference/stratum donor matchings are complete and one-to-one, and each target has 12–15 eligible donors. Evidence order and correct letter positions are exactly balanced within each group. All 288 separately certified edition and value decisions agree with the inclusive typed oracle. Synthetic fixtures verify unchanged mirror carriers, exact cutoffs, strict equality abstention, score tamper rejection before gold reads, and fail-closed held release.

The source-only tarball contains runnable code, pinned checkpoint metadata and no native role rows. Keep the three development inputs separate. The reader gets the source receipt and `dev-materialized/reader-private/wire.json`. The grader retains `dev-materialized/scorer-private/labels.json`. Use owner-only directories and a separate output parent per role. Development is untouched Llama alone. It needs one direct local grader invocation after a complete terminal seal. Application or admission stops cannot open the scorer map. Use Python 3.11 with NumPy for local grading. Set `E197_PYTHON` to that interpreter if needed. The grader writes the aggregate even if the untouched model misses the fixed competence gate and uses exit status 2 to block automation. Exact views and scorer data remain private.

The batch wrapper receives the stage directory, role, existing E191 registered model root, existing role-specific output parent, absolute role token wire, absolute role source receipt and source receipt SHA-256, in that order. It is pinned to one Joel RTX PRO 6000 with 4 CPUs and stages 60 minutes. The loaded compute stack and actual stock-path GPU causal canary remain execution-time checks. No model or remote queue action occurred during local staging.

```bash
bash grade_local.sh dev "$DEV_RUN" "$DEV_RECEIPT" "$DEV_RECEIPT_SHA" "$DEV_GOLD" "$DEV_DECISION"
```

After a verified positive decision and only then, materialize held from the separately committed typed streams using Python 3.11, tokenizers 0.22.2 and the same pinned tokenizer:

```bash
"${E197_PYTHON:-python3.11}" -B prepare_source.py --role held --tokenizer "$PINNED_TOKENIZER" \
  --source-root "$E194_AUTHORIZED_TYPED_ROOT" --output "$FRESH_HELD" \
  --dev-decision "$DEV_DECISION" --dev-sha "$DEV_SHA"
```

Both held GPU and held grading wrappers additionally require `"$DEV_DECISION" "$DEV_SHA"` as their final two arguments. The same wrapper schedules all seven checkpoints sequentially only for held. Keep role private artifacts outside the code archive. Under the dev workflow the held role bodies are never opened or hashed. The shared issue catalog and role digest manifest are prequalified source metadata. The trial measures exact closed-choice retrieval conditional on two authenticated listed editions and their declared Eastern chronology. It reports no revision class prediction, no open numeric transcription, and no end-to-end production latency.
