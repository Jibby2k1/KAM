# ReCoRD source qualification for a matched evidence-position test

The original fixed 192-token source construction stopped at **0 independent development articles**, below the required **24**. No held prompts, model outcomes or reviewer decisions were produced. This is a source capacity result for the exact registered renderer, not an evaluation of ReCoRD or model performance.

The official SuperGLUE authors' archive matched the exact 51,757,880-byte length and independent SHA-256. Only the original ReCoRD training member was opened. The exact identity pass found **65,709 passages** and **100,730 queries**, with **28,423 CNN** and **37,286 Daily Mail** tags. The author paper restricts the training set to the original CNN/Daily Mail collection and records different provenance for official development and test. Both of those ZIP members stayed closed. [Original paper and split provenance](https://arxiv.org/pdf/1810.12885) · [Author source and terms](https://sheng-z.github.io/ReCoRD-explorer/) · [Original benchmark ZIP URL and independent byte pin](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/super_glue.txt)

The prespecified, identity-hashed reservoir included 8,192 articles. A separate graph pass removed the answer arrays before decoding features and grouped by passage, exact text, and near-story or near-template links. It found **8,167 components** with **8,142 singletons**, **25 pairs**, and no larger group. The fixed study split assigned **1,676 articles in 1,670 components** to development and **6,516 articles in 6,497 components** to held. The 12,640 projected query templates carried no answer objects. Only the development phase subsequently decoded labels. No held geometry, reader wire, semantic cases or answer labels were prepared.

| First decisive mechanical result | Development queries |
| --- | ---: |
| Strict native exact answer and entity alignment | 922 rejected |
| A second matching literal entity candidate was absent | 844 rejected |
| Original article could not supply the minimum token width | 244 rejected |
| Exact entity subword coverage failed | 1 rejected |
| Equal answer placement inside distinct source windows could not be established | 319 rejected |
| Same-entity windows passed, fixed disjoint natural layout could not be assembled | 215 rejected |
| A layout candidate passed assembly and failed final prompt round-trip or alias check | 3 rejected |
| Finished all mechanical checks | 0 |
| Total | 2,548 |

The exact observed title/corpus inspection found no earlier named KAM experiment on ReCoRD. The source checked the 968 previous QASPER question fingerprints covered by the pinned portable manifests and found no query match. This is limited recorded provenance. Overlap with base model pretraining, additional undocumented adaptation and narratives on the same real-world event remains unknown.

Generated checks covered the exact original tokenizer on an invented support/sham fixture, inclusive Unicode span logic, all four position/content cells, distinct carrier and no-op parity, an injected literal answer leak, source identity keys and label removal, and independent brute-force replay of indexed near-duplicate checks. Those checks show the fixed software can realize the intended design on an admitted record. The specific natural 192-token frame failed before semantics. The filler builder selects the earliest valid disjoint spans for each width. A different formation rule could enlarge capacity, so there is no universal natural-data upper bound here.

The result is bound by `E238_RESULT_SHA256SUMS`. The portable files contain source code, aggregate counts and archive commitments. No source archive, row identifiers, private role map, source article or answer text is included. The fixture text is invented. The command below requires the already authenticated public archives and registered tokenizer, and uses the KAM historical aggregate and named public role manifests beside it. Runtime may vary from the recorded roughly 19-second one-thread replay.

```sh
shasum -c E238_RESULT_SHA256SUMS
python3 -B fixture.py /new/private/generated-geometry-check.json
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 python3 -B fixture_native.py \
  --tokenizer /approved/tokenizer.json --out /new/private/generated-native-check.json

TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 python3 -B native_census.py \
  --source-lock-sha256 73dfd2648577304151b98eb10d5fb5edbfdb30d38e08b53a0fc49cfd04d8231c \
  --archive /approved/ReCoRD.zip --identity-receipt train-identity-receipt.json \
  --tokenizer /approved/tokenizer.json \
  --prior-reference /KAM/results/general_benchmarks_evidence_loss/qasper-selector-source-capacity.json \
  --out /new/private/census
```
