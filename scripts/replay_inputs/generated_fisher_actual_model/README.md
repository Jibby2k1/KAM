# Frozen-checkpoint Fisher solver validation

The fixed K1 and widened T1 checkpoints share a paired fit seed, age, task mixture and recorded generated training hashes. The protocol pins both checkpoint fingerprints to the public LD08 attestation. The generated probe and held-out endpoints use separate random recipes and have independent input commitments. The exact model runner and aggregate receipts are included. The package uses the public checkpoint fingerprints for verification.

The locked adaptive solver accepted both K1 tasks and both independent predictive-KL equivalence checks passed. T1 took exact fallback for both tasks because the exterior bound stayed unresolved. Both T1 exact rank-four boundaries were identifiable by the exact solve at the registered scale. The two-arm gate failed. This is a numerical solver check on one checkpoint pair.

```sh
python3 -B scripts/replay_inputs/generated_fisher_actual_model/verify_receipt.py
```

A numerical rerun uses the separately attested generated-only fit directory supplied by the researcher. First restore the fixed and adaptive dependencies with `scripts/replay_kam_generated_fisher.py prepare`. See `actual_model.py --help` for the five explicit dependency and output paths. Use `freeze` before `run` and the one-thread environment in the adaptive replay README. Both checkpoint tensors and individual generated examples stay local to that rerun.
