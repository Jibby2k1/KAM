# E267 local answer-free source gate handoff

The source stage uses the exact E252 archive, source receipt and tokenizer and previously sealed E264 count-only artifacts and two review packets, all in local custody. It reads only the selected publisher ZIP members and treats top-level answer keys as unused framed spans. The previous E252 audited answer alignment remains a commitment. E267 replays the label-free question/choice join, blocks every component shared with the complete development roster, independently checks the two packets' identical 48+48 normalized clue inventories, excludes those 96 clues and every assigned held/development fact from the donor inventory, and searches exact E264 lexical and token geometry. No previously reported judgments, native label values, model data or native results enter. No external transfers.

Verify both frozen manifests and rerun the source fixture before the operator's first native call. Only the next command requires access to the existing untouched source assets. Run with an owner-only output parent. Exit 2 accompanies a valid structural-capacity stop and sealed safe counters. Exit 1 signals an input, environment or custody disagreement. Exit 0 records capacity only. The first native call belongs to the source custodian.

```sh
umask 077
shasum -a 256 -c E267_SOURCE_STAGE.sha256
python3.11 -B fixture_e267.py | diff - generated-fixture.json
TOKENIZERS_PARALLELISM=false python3.11 -B prepare_e267.py \
  --archive "$E252_ARCHIVE" --tokenizer "$E252_LLAMA_TOKENIZER" \
  --e252-source-safe "$E252_SOURCE_SAFE" --e264-structural-safe "$E264_STRUCTURAL_SAFE" \
  --e264-review-safe "$E264_REVIEW_AGGREGATE" --e264-packet-receipt "$E264_PACKET_RECEIPT" \
  --packet-a "$E264_LOCAL_REVIEW_PACKET_A" --packet-b "$E264_LOCAL_REVIEW_PACKET_B" \
  --output "$E267_PRIVATE_ROOT/structure-safe.json"
```

The operator's existing local artifacts are `openbookqa_source_e252/native-v1/{OpenBookQA-V1-Sep2018.zip,source/source-safe.json}`, the configured Llama tokenizer with adjacent configuration, `openbookqa_native_evidence_e264/{structural-safe.json,review-aggregate-safe.json}` and the prior local reviewer packet custody folder. The existing Python dependency bundle with tokenizers 0.22.2 can be supplied in `PYTHONPATH` when needed. A valid stop leaves the original evidence protocols unchanged. A pass can support a separate verified packet release. The packet code and its generated fixture are distributed separately, with no structural invocation exposing a review row.
