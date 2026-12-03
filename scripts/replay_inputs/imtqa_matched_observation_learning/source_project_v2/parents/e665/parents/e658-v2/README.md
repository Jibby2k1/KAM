# E658 owner-local development source census · representation v2

E658 counts native IM-TQA development questions with one annotated pure-data answer cell, both one-axis rival lanes and both geometrically usable author-tagged role attachments. It counts only shapes and author structural labels. The output contains complete denominators, attrition, floor decisions and source digests. It grants no model or scoring authorization.

The development objects are exact immutable Git blobs at publisher commit `de356ea6777cb527d2a44444bf7b8cf77262a7ce`. The question object is 188,843 bytes and the table object is 230,899 bytes. See the source lock for their URL and Git blob identities. The owner verifies the C-UDA computational-use condition before creating the custody receipt. Keep both objects, the source manifest and all source content owner-local. The owner directory must be mode 0700 and the manifest and development blobs mode 0600. [Pinned publisher source and annotated sample format](https://github.com/SpursGoZmy/IM-TQA/tree/de356ea6777cb527d2a44444bf7b8cf77262a7ce) · [C-UDA license](https://github.com/SpursGoZmy/IM-TQA/blob/de356ea6777cb527d2a44444bf7b8cf77262a7ce/LICENSE)

The owner receipt `source-manifest.json` has the exact keys `study`, `scope`, `publisher_commit`, `c_uda_computational_use_confirmed` and `objects`. Use study `kam-e658-imtqa-role-source-v1`, scope `official-development`, the pinned commit, and the literal boolean `true`. The objects dictionary has the exact keys `dev_questions.json` and `dev_tables.json`. Each record contains `url`, `bytes`, `git_blob_sha1` from the lock and an independently calculated `sha256` over the complete original bytes. The owner supplies the capture-manifest SHA-256 separately. Both exact buffers are authenticated before either JSON body is parsed. The parser opens only these three required input paths.

The owner command runs offline with Python 3.11 and its standard library. On completed parsing, inspect `census.safe.json`. The output directory must be fresh, and the receipt is mode 0600. The census exits 0 when it completes, with the scientific source decision in `source_qualification_passed`. It exits 2 for a custody or schema stop. A schema stop after both objects authenticate produces a distinct count-free receipt.

```sh
python3.11 -B /private/tmp/kam-dec03/imtqa_role_source_e658/stage-v2/qualify_e658.py \
  --input /private/tmp/kam-dec03/imtqa-role-owner-e658-v1 \
  --manifest-sha256 9f7809adb7dee64b55317058f96d2bb49a4ab5999861a65db1de33b13e4c904c \
  --stage-sha256 <independently-verified-E658_STAGE-sha256> \
  --output /private/tmp/kam-dec03/imtqa-role-owner-e658-v1/dev-census-v2
```

The primary structure rule compares functional roles at every physical cell location. Dense role-grid equality is checked against an independent sparse expansion of the four explicit role lists. The position-only total must reproduce the author's aggregate 40 for the complete development set. The receipt also gives the table-type-refined partition because the paper describes assignment by table type. The release schema provides no publisher group IDs, so even a numerical match supports only a rule-based reconstruction. A geometric role attachment does not measure what information the question actually requires. [Author paper, Section 3.6 and Table 2](https://aclanthology.org/2023.acl-long.278.pdf#page=5)

Run and compare the deterministic generated fixtures from a fresh path before opening owner data.

```sh
python3.11 -B fixture_e658.py --emit /private/tmp/e658-generated-replay.safe.json
cmp fixture.safe.json /private/tmp/e658-generated-replay.safe.json
shasum -a 256 -c E658_STAGE.sha256
```
