# E666 owner-local source census

No model, tokenizer, prediction, text export or materialization is part of this stage. It counts complete original source rows, exact provenance components, legal matched supervision gadgets, and original-test assessment capacity. A positive receipt supports only a separate owner decision on materialization. E658 and E660 remain closed.

Owner input has three fresh original objects only. Use exact pinned paths in `SOURCE_LOCK_E666.json`. Existing E658 owner development files and E660 train table bytes are separately bound and reused from their existing custody paths. The new owner directory is mode 0700. Captured bodies and the manifest are mode 0600. The manifest exact keys are `study`, `scope`, `publisher_commit`, `c_uda_computational_use_confirmed` and `objects`. Set study `kam-e666-imtqa-native-observation-source-v1`, scope `original-train-and-test-source-census`, the pinned source commit, and literal boolean `true` after owner approval. Object keys are `train_questions.json`, `test_questions.json` and `test_tables.json`. Every object record contains exact `url`, `bytes`, `git_blob_sha1` and independently calculated body `sha256`. The total of all three new original bodies is 2,259,680 bytes. No capture or download is implemented in this package. [Pinned publisher Git tree](https://api.github.com/repos/SpursGoZmy/IM-TQA/git/trees/de356ea6777cb527d2a44444bf7b8cf77262a7ce?recursive=1) · [Original C-UDA](https://github.com/SpursGoZmy/IM-TQA/blob/de356ea6777cb527d2a44444bf7b8cf77262a7ce/LICENSE)

The separated owner history JSON is mode 0600 with exact keys `study`, `scope`, `all_known_comparable_cases_addressed`, `audited_scopes`, `known_keys`, `attested_origin_links`. It uses the same study and scope `owner-exact-key-history`. The boolean must be true in the scope of the exact available key spaces. The audited tags include `e658-dev`, `e660-train-geometry`, and `e665-dev`. Include any other assessed prior source scope actually audited. Each `known_keys` record is `[space,hex-digest]`. The key spaces are `table-id`, `file-literal`, `file-normalized`, `source-origin`, `complete-bank-literal`, `complete-bank-normalized`, `complete-layout-content`, `type-role-merge-geometry`, `question-id` and `question-normalized`. A digest is SHA-256 of ASCII namespace, one zero byte and a compact UTF-8 JSON encoding of the value as defined in `census_e666.py`. Each optional exact attested link is `[published-role,table-id,origin-id]` using published roles `official-train`, `official-development-reserved` and `official-test`. Use empty lists only when the audited scope has no additional comparable keys or attested links. The full development author role is automatically reserved regardless of list contents. This format records the owner audit boundary and does not independently verify unrecorded exposures.

The stage has a frozen source-only stdin-free CLI. Supply independently obtained SHA-256 pins for the stage, new capture manifest and history file. It writes only mode-0600 `capacity.safe.json` in a fresh mode-0700 output directory. Review `complete_capacity_passed` even on exit 0. A typed source stop returns exit 2 with a count-free stop receipt when capture custody has already verified.

```sh
python3.11 -B /private/tmp/kam-dec03/imtqa_native_observation_e666/census_e666.py \
  --stage-sha256 <stage-sha256> \
  --new-capture /private/tmp/kam-dec03/imtqa-observation-owner-e666-v1 \
  --new-manifest-sha256 <new-capture-sha256> \
  --e658-dev-owner /private/tmp/kam-dec03/imtqa-role-owner-e658-v1 \
  --e660-train-table-owner /private/tmp/kam-dec03/imtqa-geometry-owner-e660-v1 \
  --history /private/tmp/kam-dec03/imtqa-observation-owner-e666-v1/history.private.json \
  --history-sha256 <history-sha256> \
  --output /private/tmp/kam-dec03/imtqa-observation-owner-e666-v1/capacity-v1
```

Before authorized intake, verify both manifests and replay the generated exact pass and stops.

```sh
shasum -a 256 -c E666_STAGE.sha256
(cd parents/e658-v2 && shasum -a 256 -c E658_STAGE.sha256)
python3.11 -B fixture_e666.py --emit /private/tmp/e666-replayed-fixture.safe.json
cmp fixture.safe.json /private/tmp/e666-replayed-fixture.safe.json
```
