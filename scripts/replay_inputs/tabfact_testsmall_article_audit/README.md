# TabFact Test-small article independence

The authors' **298-table** Test-small roster is an exact subset of their labeled test split. Its table IDs are disjoint from the author training and validation splits. At the Wikipedia-article level, **143** known Test-small article keys also appear in the author training or validation metadata, representing **149** Test-small tables. The training overlap accounts for **135** article keys and the validation overlap for **54**, with an intersection. The author map omits the article for **17** Test-small tables. **132** known Test-small article keys have no reported overlap across the two other splits. [Source qualification](metadata-aggregate.json) · [Independent count](independent-counts.json) · [Pinned publisher data](https://github.com/wenhuchen/Table-Fact-Checking/tree/2ab782ba42b5808076ac91fec846473aa5315a79)

The registered page-disjoint benchmark stopped at metadata. Standard table-disjoint accuracy and page-disjoint transfer pose distinct evaluation questions. The source gate uses exact normalized, percent-decoded Wikipedia page titles. Redirects and missing page bindings remain unresolved. [Frozen protocol](PROTOCOL.md) · [Author paper](https://arxiv.org/abs/1909.02164v5)

The replay needs the pinned five official `data` metadata files. The script verifies each Git object digest and emits SHA-256 commitments with a count-only report. Only the `small_test_id.json`, `test_id.json`, `val_id.json`, `train_id.json` and `table_to_page.json` files are inputs.

```sh
python3.11 -B metadata_audit.py --metadata "$PUBLISHER_DATA_METADATA" --protocol PROTOCOL.md --output replay.json
cmp metadata-aggregate.json replay.json
```
