# E221 · Literary speaker evidence metadata preflight

The author-grouped metadata ceiling clears the fixed 8-development and 24-held floor. LitBank is the narrower source for a separate qualification. All counts come from the publishers’ bibliographic indexes and the exact prior PG-19 reservation registry.

| Publisher scope | Works | Metadata components | After known historical and identity exclusions | With surname and given-initial ambiguity exclusions |
| --- | ---: | ---: | ---: | ---: |
| LitBank | 100 | 75 | 53 | 49 |
| PDNC | 28 | 19 | 15 | 15 |
| Coalesced union | 128 | 80 | 58 | 54 |

The joint graph shares 13 exact US Gutenberg IDs and 10 eligible author components with members from both publishers. Treating the two resources as independent samples would overstate coverage. PDNC’s 19 author codes associated with actual novels fall below the held floor before historical exclusions. The strict prior join replays 773 known PG-19 source IDs. All resolve to the publisher bibliography, and 131 have no parseable author credit in that abbreviated registry. Unknown work aliases and unrecovered LAMBADA book IDs make these provisional ceilings. The metadata provides no certified lower bound on eligible independent source families or quote evidence units. [LitBank publisher commit](https://github.com/dbamman/litbank/tree/3e50db0ffc033d7ccbb94f4d88f6b99210328ed8) · [PDNC publisher commit](https://github.com/Priya22/project-dialogism-novel-corpus/tree/e507a27b89a85c1e9710a897ad0b3f5a9ad73dc4) · [LAMBADA source documentation](https://aclanthology.org/P16-1144/)

Both author releases explicitly identify CC BY 4.0. LitBank’s quote speakers link to its coreference IDs. PDNC’s expanded release exposes publisher quote spans, speaker labels and text forms of referring expressions. Its README does not establish a unique byte span for every referring expression. BMDS was consulted for source format only. Its story-level evidence categories were excluded from the graph and author capacity. [LitBank coreference source](https://aclanthology.org/2020.lrec-1.6/) · [PDNC annotation source](https://aclanthology.org/2022.lrec-1.628/) · [BMDS source format](https://github.com/ahmmnd/BMDS)

A subsequent, prospectively frozen LitBank-only audit can reserve up to 12 development and 36 held author components independently. It must prove a gold quote-to-speaker and mention alignment, the same physical input and key-count geometry across intact and withheld views, and at least 8 and 24 author families that survive. Test direct attribution and distal antecedent witnesses separately. No annotation, novel body, native benchmark row, model or score was opened in E221. The aggregate includes neither work nor author rows.

## Replay

`PROSPECTIVE.md` fixes the byte scope, graph rules, floors and prospective evidence geometry. `inventory.py` authenticates the Git pointer and exact blobs recorded in the first two receipts. `capacity.py` replays the count with original private bibliographic inputs, E205’s pinned author table and the six historical metadata registries. `verify_metadata.py` independently enumerates all direct pair edges and traverses the graph before comparing the released counts. For replay, use Python 3.11 or later and the following private read-only inputs.

```bash
python3.11 -B capacity.py --pointers authority-pointers.json \
  --metadata "$PINNED_PRIVATE_METADATA" --e205 "$E205" --e160 "$E160" \
  --e176 "$E176" --archive "$HISTORICAL_SOURCE_ROOT" --output "$NEW_AGGREGATE"

python3.11 -B verify_metadata.py --aggregate aggregate.json --pointers authority-pointers.json \
  --metadata "$PINNED_PRIVATE_METADATA" --e205 "$E205" --e160 "$E160" \
  --e176 "$E176" --archive "$HISTORICAL_SOURCE_ROOT" --output "$NEW_VERIFICATION"
```
