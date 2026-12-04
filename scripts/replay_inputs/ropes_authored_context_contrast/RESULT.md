# The authored ROPES situation changes miss the independent-source gate

The 974 author original–edit pairs align exactly and share their answer item IDs across files. Of 355 pairs with a changed situation and unchanged background and question, 83 survive the historical source reservations, 64 have distinct answers, and 10 preserve unique answer mentions in the same order. Those 10 pairs represent **one calibration and two held source components**, below **24 and 72**. This closes the primary situation comparison before reader scoring. [Frozen rules](SOURCE_PROTOCOL.md) · [Aggregate](ropes-authored-context.safe.json)

| Fixed-question lane | Original pairs | History-clean | Opposite answer | Same-order unique answer mentions | Calibration / held components |
| --- | ---: | ---: | ---: | ---: | ---: |
| Situation changed | 355 | 83 | 64 | 10 | 1 / 2 |
| Background changed | 333 | 24 | 17 | 8 | 0 / 3 |

The pair graph has 97 contrast components, and historical reservations reach 76. The remaining **21 components across every edit type** are already fewer than the 96 required by the primary gate even before applying its answer filters. All training and development rows from the pinned ROPES archive and the exact available SciQ, scoped OpenBookQA and eQASC projections entered the source history audit. Independent semantic review and reading models were downstream of this gate. The available scope excludes two other project projections whose exact rows were unavailable. [Earlier source overlap conventions](../ropes_context_swap_source/README_E311.md) · [Author contrast methods](https://aclanthology.org/2020.findings-emnlp.117.pdf#page=16)

Two complete replays with different Python hash seeds produce identical aggregate bytes. The local source utility authenticates the two author data blobs and the earlier reservation artifacts. The generated fixture checks array alignment, role assignment and attrition. The safe receipt SHA-256 is `2c51b5f9d4320c7f8b3d0776b7f3c3166f88fed6d1fdd888a89e19ef82397a4b`.
