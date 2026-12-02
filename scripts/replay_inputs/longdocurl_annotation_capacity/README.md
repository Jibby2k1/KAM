# LongDocURL authored annotation capacity

One pinned publisher annotation file supplies **2,325** benchmark questions across **396** official PDF IDs. The census counts distinct questions with opposing annotated page evidence within the same PDF ID. It conservatively joins IDs that share exact normalized question wording and chooses at most one strong-first pair per resulting source component.

| Conditional annotation phenotype | Source components with an ordinary pair | With at least two exclusive evidence pages per side |
| --- | ---: | ---: |
| Different surface templates | **300** | **212** |
| Same publisher image window | 284 | 170 |
| Distinct recognized generation families | 161 | 106 |
| Both questions publisher-tagged text-only | 98 | 56 |

The unrestricted annotation count clears the fixed 200/60 floors. The text-only subset misses both. Some questions are constructed semi-automatically. The annotations provide page coordinates in publisher-defined windows, and the census conditions on a common physical PDF and its ordered pages. No PDF, image, encoder or model was loaded. A separate validation must establish physical page identity, prior-source independence and modality before declaring a fresh model assessment. [Exact count](receipts/census.safe.json) · [Pinned transport](receipts/transport.safe.json) · [Source and generated controls](E513_SOURCE.tar.gz) · [Publisher release](https://huggingface.co/datasets/dengchao/LongDocURL) · [Author paper](https://aclanthology.org/2025.acl-long.57/)

The public publisher tree has example files for three source PDFs and no small manifest for all 396. The upstream SafeDocs extraction logs concern the upstream collection and cannot independently authenticate the publisher's packaged bytes. A separate multimodal study needs a joined identity, page-count and digest manifest before downloading full carrier sets. The text-only count stops the sentence-level matched geometry study here. [Author source](https://github.com/dengc2023/LongDocURL) · [SafeDocs collection](https://digitalcorpora.org/corpora/files/)
