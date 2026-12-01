# E177 source replay for distal key add-back

This package freezes a new **384-passage** panel from the authors' development corpus. It tests whether the keys of one distant literal target mention can recover part of the full-context advantage over the last 32 context tokens. The panel excludes all 384 E171 scored passage groups and has zero exact normalized overlap with the 5,153 original E164 test rows. Source text, model inputs, and scorer roles are kept in separate private directories. The source qualification used zero model outcomes. [Exact design](PROTOCOL.md) · [Count-only source receipt](source-receipt.json)

| Source and geometry check | Count |
| --- | ---: |
| Prior qualified passage groups | 1,214 |
| Qualified groups after E171 exclusions | 830 |
| Fresh selected groups | 384 |
| One-key / two-key add-back spans per case | 288 / 96 |
| Target subtokens per condition | 480 |
| Original physical input min / median / max | 60 / 79 / 153 |
| B8 batches per physical view | 50 |
| Largest allowed key set after add-back | 35 |
| Exact causal key sets at scored positions | 1,920 |

The independent audit reconstructs original text and tokens using the exact tokenizer file. Across all four views, it independently enumerates the allowed position set through each causal predecessor. It finds 768 exact target and matched non-target spans. It also records 40,382 genuine early query rows across the three restricted conditions that have no earlier-or-current visible key. These rows are unscored and inaccessible as keys. GPU preflight must verify finite behavior and inaccessible-key mutation parity in the actual model. The sham is structurally matched and non-target. Semantic irrelevance was unreviewed. Exact passage disjointness does not resolve book reuse or near duplicates. [Independent source audit](locator-audit.json)

The four views are full, last 32, last 32 + distant A, and last 32 + distant B. Every view retains original token IDs, positions, padding and prior teacher-forced target subtokens. The two sealed original positions per source have the same key count and same 16-token distance bucket. The A/B assignment is deterministic and held separately for grading. The register tests recovery and specificity in untouched Llama as a conjunction. KAM/dot differences are secondary and descriptive. [Machine-readable lock](protocol.json)

## Replay

```bash
shasum -a 256 -c SHA256SUMS
python3 -B verify_public.py
```

Private replay uses Python 3.11, Transformers 5.14.0, tokenizers 0.22.2, and the pinned inputs. Paths are supplied explicitly and the output directory must be new and owner-only.

```bash
python3.11 -B build_wire.py --qualifier "$E171_QUALIFIER" --qualification-receipt "$E171_QUALIFICATION_COUNTS" --development "$AUTHORS_DEVELOPMENT" --e164-test "$E164_ORIGINAL_TEST" --tokenizer "$PINNED_TOKENIZER_DIR" --e164-source-receipt "$E164_SOURCE_COUNTS" --e168-source "$E168_LEXICAL_SCANNER" --e171-builder "$E171_WIRE_BUILDER" --e171-protocol "$E171_WIRE_PROTOCOL" --e171-receipt "$E171_SOURCE_COUNTS" --e171-groups "$E171_PRIVATE_GROUPS" --out "$NEW_PRIVATE_DIR"
python3.11 -B verify_wire.py --wire "$NEW_PRIVATE_DIR" --e171-receipt "$E171_SOURCE_COUNTS" --e171-groups "$E171_PRIVATE_GROUPS" --original-protocol "$E171_QUALIFIER_PROTOCOL" --e168-source "$E168_LEXICAL_SCANNER" --development "$AUTHORS_DEVELOPMENT" --e164-test "$E164_ORIGINAL_TEST" --tokenizer "$PINNED_TOKENIZER_DIR" --output "$NEW_PRIVATE_AUDIT"
```
