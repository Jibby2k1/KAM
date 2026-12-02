# E252 source and scoring handoff

The designated author archive is available and pinned. Its initial metadata and the exact author scorer code passed verification without downloading the dataset or opening any question or answer. The default score is 500-question publisher-order accuracy, with separate four-choice label NLL and finite-tie accounting. The original code's multi-label scoring generality is restricted to one letter per question, so the ordinary exact accuracy agrees with the published algorithm under the proposed reader. The source-only synthetic checks pass. No model output or external benchmark member has been opened.

The original code repository's Apache license and the dataset card's unknown marker have different scope. The staged action uses the explicitly offered publisher release for local research evaluation. Keep corpus rows in private storage and publish only aggregate comparisons. The parent may use the separate author SciQ source under CC BY-NC 3.0 if experimental dissemination requires clearer data licensing.

From an isolated private directory, use the exact manifest and source lock. The optional transfer below is one fixed author ZIP (1,446,098 bytes; hard upper cap two million). It does not decompress rows. Omit `--fetch` to authenticate a preexisting exact copy.

```sh
umask 077
shasum -c E252_STAGE.sha256
python3 -B transport.py --fetch \
  --lock-sha256 0a4bd42b84a7b3947cdbc60c5137d34c550b8d3e38f10549b91d3f4326466ac4 \
  --archive /approved/local/OpenBookQA-V1-Sep2018.zip --out /approved/local/transport-receipt.json
```

A later authorized source-custody run reads only Main and matched Additional development and test, plus the public core book. It verifies the complete announced primary denominator and the author all-A result of 138 correct out of 500. It emits model-ready prompts and answers as separate local private files without running any model. Deploy only the appropriate prompt file to an inference process. Keep the truth and source scores off that process. It will report the optional component-isolated calibration gate after verifying all required alignments. Missing, mismatched or ambiguous `fact1` rows cannot introduce evidence into the standard benchmark. The optional evidence phase remains unbuilt and separate.

```sh
TOKENIZERS_PARALLELISM=false python3 -B source_custody.py \
  --lock-sha256 0a4bd42b84a7b3947cdbc60c5137d34c550b8d3e38f10549b91d3f4326466ac4 \
  --archive /approved/local/OpenBookQA-V1-Sep2018.zip --transport /approved/local/transport-receipt.json \
  --transport-sha256 TRANSPORT_RECEIPT_SHA --tokenizer /approved/tokenizer.json \
  --out /approved/local/openbookqa-source-custody
```

The optional prior identity input accepts an externally authenticated deduplicated SHA list and exact normalization metadata. Leave it absent if no relevant guarantees can be reconstructed, retain the earlier named KAM search, and report the limited recorded-history claim. The scorekeeper separately verifies the complete 500 ordered label-logit distribution rows and all input seals before reading private truth. Its output contains only the ordinary accuracy and conditional multiple-choice NLL, with no logits or case labels. This stage deliberately contains no model backend, HPG invocation or evidence-bearing reader condition.
