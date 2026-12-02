# E223 · LitBank matched speaker-evidence source stop

Two of 12 frozen development author families met the matched-mask requirements, below the floor of eight. The aligned annotation supplied 197 quotation/speaker links and 3,023 exact mention spans. Only three quotations in two families passed the matched-mask geometry. The 36 held families remained sealed. This is a source feasibility result with no human or model evaluations. [LitBank pinned source and attribution](https://github.com/dbamman/litbank/tree/3e50db0ffc033d7ccbb94f4d88f6b99210328ed8) · [Publisher format](https://raw.githubusercontent.com/dbamman/litbank/3e50db0ffc033d7ccbb94f4d88f6b99210328ed8/quotations/README.md) · [Speaker attribution study](https://aclanthology.org/2020.emnlp-main.47/)

| Sequential development filter | Independent families | Quotations |
| --- | ---: | ---: |
| Frozen roster | 12 | — |
| Nonempty exact files, aligned quote span and speaker | 10 | 197 |
| Named speaker in the fixed local reporting construction | 7 | 25 |
| An eligible distinct named foil | 5 | 17 |
| A same-side non-speaker sham candidate | 5 | 17 |
| Exact equal-width masks in the same 16-token distance bin, invariant to the mirrored candidate order | 2 | 3 |

The source ceiling misses the floor even before final mask matching. Thirty-six quotations have a diagnostic pronoun/reporting-verb and distal antecedent pairing before sham tests. Their availability as independent qualifying units remains unknown. Any new construction requires its own source lock and role separation. This result conditioned on disjoint LitBank author families and the available E221 historical reservations. It leaves 131 unresolved historical author credits and unknown LAMBADA work identities in scope as limitations.

The first filename check required `.tsv` extensions and admitted zero exact bundles. The published tabular annotation files reside under the pinned `quotations/tsv` and `coref/tsv` directories with `.ann` extensions. The documented correction resolved ten exact positive bundles and found two empty quotation objects. Both source-lock receipts are preserved. Seven direct tree requests read 199,912 metadata bytes. Thirty development artifact reads used 342,163 verified annotation and carrier bytes. The total 542,075 bytes include no full books or original-prose fallback. Only the originally fixed development author families were opened.

Every displayed span was checked by independent sentence-wise and flat token reconstruction. The generated fixture verifies exact lexical payload recovery, fixed true and sham positions across candidate order, and rejection of literal misalignment and duplicate named evidence. The native count-only census reproduced byte-for-byte under the pinned tokenizer. No native passages, node IDs, model outputs, reviewer files or individual labels are included here.

## Replay

`PROTOCOL.md` and `DEVELOPMENT_EXECUTION.md` fix source boundaries and mechanical filters. `freeze_roster.py` reproduces the grouping and hash rank with authorized E221/E205 metadata and historical source manifests. The original nonce-salted roster commitments require the archived private inputs. `source_transport_v1.py` preserves the observed extension stop and `source_transport.py` verifies the two scope-matched directory trees for the exact path correction. The receipts report actual transport counts and aggregate pins.

Use Python 3.11 with `tokenizers` and the pinned historical tokenizer. Run the generated fixture and count audit separately. The private source directory must have the exact archived capture receipt and development artifact index. Keep all row-level input and output under private custody.

```sh
python3.11 -B fixture_geometry.py --tokenizer "$TOKENIZER" --output "$NEW_FIXTURE"
python3.11 -B audit_geometry.py --source "$ARCHIVED_DEV_CAPTURE" \
  --tokenizer "$TOKENIZER" --output "$NEW_COUNT_DIRECTORY"
```
