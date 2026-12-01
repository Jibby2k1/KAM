# E171 · Blinded source preparation for the native key mask

This stage freezes **384** passages from the **1,214** structurally qualified groups in the authors' separate development split. It uses the first fixed passage hashes and inherits the prior target and sham loci by exact commitment. The earlier source-edit variants remain a separate prospective experiment. This stage has no model scores. [Protocol](PROTOCOL.md) · [Source receipt](source-receipt.json)

| Verified input property | Count |
| --- | ---: |
| Exact source/tokenizer roundtrips | 384 |
| One-key target/sham pairs | 293 |
| Two-key target/sham pairs | 91 |
| Padded target/sham span roundtrips | 768 |
| Preserved target predecessor positions across masks | 950 |
| Collateral nonspace characters in either mask | 0 |
| Scored target tokens in one view | 475 |

Both spans include precisely one adjacent whitespace character per case. They share the same 16-token distance bucket and key count. The matched sham is a non-target lexical occurrence. Audited semantic irrelevance is unavailable. Exact-word and whole-word likelihood grading later use original target tokens in all three conditions. Full context and both diagnostic masks use the same original sequence and physical batch layout. [Independent CPU locator audit](locator-audit.json)

The inference wire contains two unlabeled key sets A and B, and the scorer's owner-only map supplies their roles after sealed inference. It retains 384 exact normalized groups and no mixed duplicate-group records. At B8 it uses **50** batches per view over widths 64, 96, 128, and 192. Raw text, tokens, rowwise hashes and scorer roles remain private. Only count data and commitments are in this package.

Replay with the pinned earlier E171 source qualification, original author development Parquet, E164 test input and source receipt, E168 lexical scanner and attested Llama tokenizer. Build source and scorer folders in a fresh owner-only path.

    python3.11 -B build_wire.py --qualifier "$E171_OLD_QUALIFIER" --qualification-receipt "$E171_COUNTS" --development "$DEV_PARQUET" --e164-test "$E164_TEST" --tokenizer "$TOKENIZER" --e164-source-receipt "$E164_SOURCE_RECEIPT" --e168-source "$E168_SCANNER" --out "$PRIVATE"
    python3.11 -B verify_source_wire.py --wire "$PRIVATE" --development "$DEV_PARQUET" --tokenizer "$TOKENIZER" --e168-source "$E168_SCANNER" --output "$PRIVATE_AUDIT"
    python3.11 -B verify_public.py

The CPU check loads the raw registered tokenizer file independently and recomputes both original lexeme spans, padded disabled positions and each target's causal predecessor.
