# Where cached decode diverges from complete prefill

The complete cached decoder missed its locked vocabulary parity gate. Compare both 4×8K prompt groups from the failed run at the aligned 64-token start. Keep every input and the exact same checkpoint. Replay each archived group's vocabulary token-match and confident-disagreement counts before attributing a change.

For each of 32 layers and 64 replayed positions, record changed elements, maximum error and mean absolute error under two interventions. First run the cache on the exact BF16 query, key and value parameters observed in ordinary full-sequence prefill. Then record the queries, keys, values and attention outputs from the fully integrated cached run. Check the protected route at the start of each of the two replayed tiles and record changes in both ordered slots and block membership. This separates within-layer cache arithmetic from changes to inputs and hard decisions somewhere in the full stack.

The fixture and primary statistics are those of a previously evaluated diagnostic panel. The output describes that panel. A repair must pass the original integrated gate and a separate holdout before timing. [Original model-level fidelity comparison](FULL_CACHED_PROTECTED_DECODE.md#integrated-result)
