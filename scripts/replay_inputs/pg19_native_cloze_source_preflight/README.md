# E205 independent native-cloze source preflight

The official Children’s Book Test assigns 98 books to train, five to development and five to test. Its test cannot support a 192-book holdout even though it contains 10,000 questions. Its word is chosen within a sentence from ten offered candidates. The IBM BookTest paper states that each part uses disjoint books, but gives no authenticated held book inventory and no exact number of held books. Its author link redirected to a Box folder that returned HTTP 404 on the bounded recorded HEAD. FAIR’s exact archive destination reported 120,547,669 bytes. Neither archive was fetched. [CBT paper](https://arxiv.org/abs/1511.02301) · [FAIR CBT loader and archive digest](https://github.com/facebookresearch/ParlAI/blob/main/parlai/tasks/cbt/build.py) · [IBM BookTest paper](https://arxiv.org/abs/1610.00956)

The proposed source is a constructed narrative final-word assay drawn from PG-19’s publisher-train books, with independent internal development and held roles. The metadata join authenticated all 28,752 publisher object IDs and exact matching Gutenberg links, including 28,602 train objects. Of 6,203 training objects in the fixed size band, 5,935 remain after 268 exact known prior ID exclusions. Removing 26 normalized historical display-title collisions leaves 5,909. They represent 5,816 exact normalized display-title values, an upper bound under the locked title grouping. The entire 100-book official test source is already in the historical E160 candidate reserve and yields zero newly eligible IDs under the strict prior-source rule. [PG-19 publisher release](https://github.com/google-deepmind/pg19)

The independent Gutenberg author, genre and edition-family gate remains pending. The official machine-readable catalog returned HTTP 503, and the shorter publisher title strings cannot certify independent narrative families. The LAMBADA artifacts examined in prior work lack recoverable book IDs. Exact text overlap and its scope would need separate authenticated checks before the book panel is frozen. The 304-family roster and 192-family held floor have no qualified denominator yet. No book prose, cloze data archive, model weights or outcomes were opened. No candidate book IDs, bibliographic rows or held memberships are included here. [Project Gutenberg catalog](https://www.gutenberg.org/ebooks/offline_catalogs.html) · [Project Gutenberg license](https://www.gutenberg.org/policy/license.html) · [LAMBADA source paper](https://aclanthology.org/P16-1144/)

`PROSPECTIVE.md` fixes sources, source floors, role isolation, final-word geometry and model competence before prose. `NEXT_METADATA_AND_SAMPLE_SIZE.md` records one bounded, prospective official catalog retry and sample-size sensitivity. The retry was not executed. `author-metadata-receipt.json` has aggregate publisher pins and byte counts. `capacity-counts.json` separates exact publisher/test counts from the title-only candidate ceiling.

## Replay

The package gives the exact prior input total and digests. Private title/object metadata and historical source manifest rows stay in the source archive. The bounded collection commands may return a different transport status later. Use a fresh working directory for each acquisition command because outputs use exclusive creation. `publisher_metadata.py` requests only metadata from the PG-19 publisher API. On Python 3.11 or newer, `capacity_receipt.py` verifies the exact preserved private inputs, including the authorized E160 reader and six source manifests, before reproducing the count-only receipt. Use the original pinned private snapshot to reproduce the historical count.

```text
python3.11 -B capacity_receipt.py \
  --publisher /path/to/private/author-metadata-v1 \
  --e160 /path/to/private/llama_adapter_gauge_e160 \
  --e176 /path/to/private/native_matched_acquisition_e176 \
  --archive /path/to/historical/source-manifest/root \
  --output /path/to/new-replayed-capacity-counts.json
```
