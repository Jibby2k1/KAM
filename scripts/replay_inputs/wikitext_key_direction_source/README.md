# WikiText source qualification for a held key-direction replication

The official WikiText-103 raw second training shard is **157,088,770 bytes** and matches its pinned publisher digest. Reserve the first training shard and publisher validation and test, the exact prior archive-title inventory and the 480 previously scored titles. Use the second training shard to form disjoint source article components. [Pinned original source revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1) · [Role separation and source audit](source/PROSPECTIVE_E249.md)

E243's original source attempts to draw a fixed evaluation window from each selected article. Its exact source guard stops after finding a selected 129-byte window identical to an aligned prior or cross-role window. HiPerGator CPU job **53762887** records the stop in **31 seconds**. It produces no training or held payload. The separate title inventory projection completed and stayed in custody.

The new E249 registration flags repeats before selecting any role, with new role salts. A candidate window must occur once across the complete aligned second-shard windows and zero times in the archived aligned prior windows. Article/title components remain disjoint. The source population now conditions on globally unique aligned windows in these archives.

| Exact source metric | Count |
| --- | ---: |
| Candidate aligned occurrences | 2,079,966 |
| Occurrences in repeated candidate windows | 23,393 |
| Occurrences matching a prior aligned window | 23,830 |
| Occurrences in both groups | 605 |
| Globally fresh candidate occurrences | 2,033,348 |
| Eligible fresh source groups | 13,566 |
| Training windows / article groups represented | 160,000 / 1,109 |
| Development / held article groups | 256 / 256 |

CPU job **53763918** completes in **38 seconds**. It materializes only the training and development byte windows and separate opaque held coordinates. All role intersections with selected and archived aligned windows are zero. The commitment describes this aligned-window comparison and the pinned title inventories. Redirect equivalences and exact substrings at other offsets remain outside that scope.

The separate verified E243 generated L4 admission keeps the same three model geometries and timing rules for E249. Minimum observed training throughputs are **214,117**, **207,505**, and **193,964** byte labels per second for identity, first-layer key shaping and all-layer key shaping. The serial three-cell job projection is **362 seconds**, with measured peak proxy memory **515.9 MB**. This is generated compute readiness. [Source receipt](receipts/qualification.json) · [Generated timing receipt](receipts/generated-admission.json)

Run `shasum -a 256 -c SHA256SUMS` and `python3.11 -B verify_source.py` to recheck the published aggregate arithmetic and seals. Author archive text, selected window IDs, opaque title rows, train/dev bytes, and held coordinates stay private.
