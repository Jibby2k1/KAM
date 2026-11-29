# Where cached decode diverges from complete prefill

The complete cached decoder missed its locked vocabulary parity gate. Compare both 4×8K prompt groups from the failed run at the aligned 64-token start. Keep every input and the exact same checkpoint. Replay each archived group's vocabulary token-match and confident-disagreement counts before attributing a change.

For each of 32 layers and 64 replayed positions, record changed elements, maximum error and mean absolute error under two interventions. First run the cache on the exact BF16 query, key and value parameters observed in ordinary full-sequence prefill. Then record the queries, keys, values and attention outputs from the fully integrated cached run. Check the protected route at the start of each of the two replayed tiles and record changes in both ordered slots and block membership. This separates within-layer cache arithmetic from changes to inputs and hard decisions somewhere in the full stack.

The fixture and primary statistics are those of a previously evaluated diagnostic panel. The output describes that panel. A repair must pass the original integrated gate and a separate holdout before timing. [Original model-level fidelity comparison](FULL_CACHED_PROTECTED_DECODE.md#integrated-result)

## HPG attribution

Both prompt groups reproduced the archived vocabulary disagreement counts. Across the eight 4×8K aligned presentations, all 67,108,864 protected attention elements and all route memberships matched when the cache received identical BF16 query, key and value inputs from full-sequence prefill. Flash differed in 5,309,006 attention elements under the same fixed-input check. In the integrated path, key and value projections diverged at layer zero under both policies. Protected query projections first differed at layer one. Protected routes changed membership in 1,154 of 16,384 head-by-tile lists, or 7.04%.

The within-layer protected cache reproduced the fixed-projection reference, while the integrated implementation saw different projection inputs and made different hard routing decisions. A causal intervention that holds just those route memberships fixed is the next way to measure their share of the full-model discrepancy. [Attribution summary](../../results/general_benchmarks_evidence_loss/decode-attribution-summary.json) · [Numeric traces](../../results/general_benchmarks_evidence_loss/decode-attribution-outcomes.json.gz) · [Diagnostic](../../scripts/diagnose_kam_cached_decode.py)
