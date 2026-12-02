# TimeDial E402 owner stage

The owner projection uses the existing E389 source data, source-v2 parser and tokenizer inventory. It verifies the five original artifact commitments from the original owner nonce and source bytes. It writes a new numeric wire, a reader receipt and a private custody pointer to the existing gold key. The reusable geometry and grade fixture uses generated cases only.

```sh
shasum -a 256 -c E402_OWNER_STAGE.sha256
python3.11 -B fixture_e402.py --parent-source-stage /owner/e389-source-v2 \
  --output /owner/fresh-generated-check.safe.json
cmp GENERATED_OWNER_E402.safe.json /owner/fresh-generated-check.safe.json
```

Project in a new owner-only directory.

```sh
python3.11 -B project_e402.py \
  --input /owner/authenticated-e389-original.json \
  --tokenizer /owner/frozen-tokenizer \
  --e389-source-stage /owner/e389-source-v2 \
  --e389-projection /owner/original-e389-projection \
  --e389-reader-sha256 E389_READER_PIN \
  --e389-source-sha256 E389_SOURCE_RECEIPT_PIN \
  --e389-custody-sha256 E389_CUSTODY_PIN \
  --authorization authorized-owner-E402-TimeDial-same-panel-balance-projection \
  --output /owner/new-e402-projection
```

Keep the original data, both owner custody records and the E389 grade key local. The prediction-only sealer checks the two original layout scores before grade release. A successful seal attests exact original full 0/2 scores for 2,208 rows in every reader. The grade verifies that seal and reauthenticates the seven prediction packages before using the original key.

```sh
python3.11 -B grade_e402.py \
  --results /owner/sealed-e402-readers \
  --reader-receipt /owner/new-e402-projection/reader-stage/reader-receipt.json \
  --receipt-sha256 E402_READER_PIN --stage-sha256 E402_COMPUTE_STAGE_PIN \
  --seal /owner/e402-qualification.safe.json --seal-sha256 E402_QUALIFICATION_PIN \
  --custody /owner/new-e402-projection/owner-private/custody.private.json \
  --custody-sha256 E402_CUSTODY_PIN \
  --e389-projection /owner/original-e389-projection \
  --output /owner/new-e402-aggregate.safe.json
```

The result is official TimeDial 2-best accuracy under the frozen prompts and estimators. E402 rescored the E389 panel under additional layouts and visibility conditions. Its aggregation is conditional on the original three matched checkpoint pairs and original source proxy components.
