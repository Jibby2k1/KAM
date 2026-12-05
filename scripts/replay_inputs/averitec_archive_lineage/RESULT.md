# Can archived AVeriTeC pages establish independent reporting?

Only **11 of 36** sampled training claims had recoverable evidence text from two different hosts answering the same annotated question. The prespecified minimum was 24 claims. The audit therefore stops before fitting a reader or examining the development and blind test splits.

| Coverage measure | Count |
| --- | ---: |
| Sampled training claims | 36 |
| Same-question cross-host URL pairs | 40 |
| Distinct annotated source locators within claim | 77 |
| Locators with at least 80 archived words | 37 |
| Locators recovered directly from an annotated gold entry | 34 |
| Usable pairs after excluding the relevant verdict host | 11 |
| Pairs flagged by the strict shared-text screen | 0 |

The sampling roster took 12 eligible claims from each training shard, ordered by a fixed hash. Eligibility used only the annotated question and number of URL hosts. The two publishers' training indexes matched byte for byte. HTTP range retrieval read selected members from the official training archive and checked the compressed archives' CRCs. The audit recovered three of the usable pages from a non-gold search entry with the exact same URL. It excluded the matching verdict host within each instance and left metadata-only or short pages out. No claim verdict, article justification or held outcome entered the audit. [AVeriTeC paper](https://papers.neurips.cc/paper_files/paper/2023/hash/cd86a30526cd1aff61d6f89f107634e4-Abstract-Datasets_and_Benchmarks.html) · [Frozen archive directory](https://huggingface.co/chenxwh/AVeriTeC/tree/fcdcd2bd57148feffa0e574e901c8dc9e7e48876/data_store/knowledge_store/train)

Among the 11 recovered pairs, the longest contiguous normalized word match was eight words. Two pages can cite the same upstream source in different words, so absence of lexical overlap gives no independent-lineage label. Unavailable pages and unverified dates reduce scope further. The result is an archive-coverage measurement on a targeted training sample, without an estimate of reader performance or the prevalence of syndicated reporting in the full dataset.

The replay reconstructs the sample and returns aggregate counts. Source URL records, raw source pages and the candidate pairs are kept outside the public repository. The 36 selected archive members total about 948 MB compressed, compared with 63.5 GB for the three full training shards. An independent local rerun reproduced the audit output byte for byte. [Qualification and decision rules](LINEAGE_GATE.md)

## Replay

Use the pinned [training metadata](https://raw.githubusercontent.com/MichSchli/AVeriTeC/7c62d1ec8df3fb560d6efe2b85fa191135636f81/data/train.json) as `raw/train.json` and the pinned [shared-task training index](https://huggingface.co/chenxwh/AVeriTeC/resolve/fcdcd2bd57148feffa0e574e901c8dc9e7e48876/data/train.json) as `raw/shared-task-train.json`. The scripts verify that both indexes have the same pinned hash. Run `python3 archive_sample.py 12 /tmp/averitec-range-replay.json`, then `python3 lineage.py /tmp/averitec-range-replay.json /tmp/averitec-private-replay.json`. The second command prints only aggregate counts. Compare them with [the aggregate receipt](lineage-result.json). Python 3.12 and curl were used.
