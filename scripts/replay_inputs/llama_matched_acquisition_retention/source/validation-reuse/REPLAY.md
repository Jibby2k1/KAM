# E176 source-only validation reuse replay

The strict initial audit remains the recorded original result at
`03df65592504dfe9170f17777a7b6a2f3aa28416e7554eb582f18d899e5d3c1f`.
The original preadmission source panel seal is
`df78e4d452336c19fd8ef1e1596bea28a34a6fe1c549091a9cba9f1981d991a4`.
This extension verifies the predeclared same-source old-development
exception before a model run.

The separate private raw document fingerprint map comes from the two
already acquired source objects. Its SHA-256 is
`b764ee6da6f9305e5cc8e97c868c8b374888e3786fc0fa14eafa0c1e368fe965`.
Do not export the map or private source rows.

```sh
sha256sum -c SOURCE-EXTENSION-LOCK.sha256
python -B prove_reuse.py --original "$FAILED_STRICT_RECEIPT" \
  --publisher-projection "$PRIVATE_DOCUMENT_FINGERPRINTS" \
  --fit-source "$FIT_SOURCE" --held-source "$HELD_SOURCE" \
  --anchor "$ORIGINAL_REGISTERED_ANCHOR" --output "$NEW_AUDIT_RECEIPT"
python -B finalize_reuse.py --original-source "$FIT_SOURCE/data-seal.json" \
  --original-audit "$FAILED_STRICT_RECEIPT" --extension "$NEW_AUDIT_RECEIPT" \
  --extension-sha "$NEW_AUDIT_SHA" --output "$NEW_SOURCE_SEAL"
```

Use the original registered tokenizer files and NumPy and Transformers
on the CPU custody host. The reader opens only committed source arrays,
lineage, the two original validation corpora and tapes, and tokenizer
metadata. It does not load pretrained model weights. The checker
cannot change the old development rows or any held/fit source group.
Its only possible change in admissibility follows bitwise tape replay and
the complete exact source document/project and offset identity proof.
