# MATRES supplies one complete temporal contrast trio

The authored release contains **239 original event groups and 401 edits across 19 Platinum articles**. The registered source rule finds **56 groups** with an eligible reorder that preserves the event start order, and **6 groups** with an eligible cue change that reverses it. Just **1 group in 1 article** contains both. The planned comparison required **24 groups in at least 8 articles**. The stop concerns the availability of controlled pairs. [Frozen source protocol](PROTOCOL.md) · [Authors’ study](https://aclanthology.org/2020.findings-emnlp.117.pdf#page=14)

Each side’s labels refer to the first and second surface event positions. The audit matched the marked trigger identities before interpreting BEFORE or AFTER across versions. A preserving edit had to swap two contiguous blocks of words while holding the two events’ canonical start order fixed. A reversal had to replace only an approved temporal expression, retain their textual order and reverse their canonical relation. The stricter cue rule leaves six candidates before requiring a preserving partner. The exact TORQUE text and cross-article duplicate checks reserved zero additional articles in the scoped audit. [Earlier article-ID check](../matres_torque_article_overlap/README.md)

The source stopped before semantic case review or model inference. The aggregate SHA-256 is `6512552abfaad94ec112057cdd7800dfa3f06e032353d1ab787394b0c1e9516b`. Its Python 3.11 replay authenticates the released CSV and both XML files, the prior TORQUE cache, and the prior article-ID result. Released XML text includes two literal greater-than characters in token content, and its converter serializes 62 empty reason cells as `nan`. The flat record parser handles those representations while preserving the registered source and eligibility gates. The generated fixture and three independent executions match. [Aggregate receipt](matres-temporal-trio.safe.json) · [Census program](qualify_matres.py)

```sh
python -B fixture_qualify_matres.py
python -B qualify_matres.py --csv "$MATRES_CSV" --original "$MATRES_ORIGINAL_XML" \
  --perturbed "$MATRES_PERTURBED_XML" --overlap-receipt ../matres_torque_article_overlap/matres-torque-overlap.safe.json \
  --platinum-metadata "$PLATINUM_TREE_METADATA" --commit-metadata "$PLATINUM_COMMIT_METADATA" \
  --torque-cache "$TORQUE_DEV_CACHE" --out matres-temporal-trio.replay.safe.json
```
