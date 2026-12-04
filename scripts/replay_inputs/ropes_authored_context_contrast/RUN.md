# Replay the ROPES author contrasts

The owner materializes the two exact author objects, replays the historical source graph, and renders the earlier E314 prompt with the pinned tokenizer. The output directory contains an inference role with tokens and a separate scorer role with pair identities and answers. Independent materializations bind identical files. [Frozen evaluation](STANDARD_EVALUATION.md) · [Source and overlap commitments](SOURCE_PROTOCOL.md)

```sh
python -B materialize_standard.py --original "$ORIGINAL" --edit "$EDIT" \
  --archive "$ROPES_ARCHIVE" --sciq "$SCIQ_ARCHIVE" --openbook "$OPENBOOK_PROJECTION" \
  --eqasc "$EQASC_DEV" --source-census ropes-authored-context.safe.json \
  --e314-reference "$E314_SOURCE" --tokenizer "$LLAMA_TOKENIZER" --out "$PRIVATE_CUSTODY"
```

For the native repair, stage the unchanged E314 engine already verified by the development runs and a manifest binding `STANDARD_EVALUATION.md`, `BATCH_AMENDMENT.md`, both worker modules, the amended generated fixture and `standard_contrast_b8.sbatch`. Copy only the inference files to the worker directory. Use the batch amendment’s 244 physical batches of eight and 1,948 scored ordinals. [Batch amendment and first admission stop](BATCH_AMENDMENT.md)

```sh
sbatch standard_contrast_b8.sbatch "$STAGE" "$SOURCE_MANIFEST_SHA" \
  "$STAGE/inference" "$SOURCE_RECEIPT_SHA" "$STAGE/work" "$LLAMA_MODEL"
```

After all seven slots finish, seal their timing, completion and prediction artifacts while the scoring role is separate. Independently record the resulting digest, place the exact scorer `gold.json` in `STAGE/owner/` with owner-only access, and submit the CPU grade. The release includes aggregate results and the verified receipt hashes.

```sh
bash "$STAGE/grade_standard_contrast.sbatch" "$STAGE" "$ARRAY" joel.harley seal
sbatch --partition=hpg-default --account=uf-dsi --qos=uf-dsi --cpus-per-task=1 --mem=4G --time=00:10:00 \
  "$STAGE/grade_standard_contrast.sbatch" "$STAGE" "$ARRAY" joel.harley grade \
  "$OUTPUT_MANIFEST_SHA" "$SOURCE_RECEIPT_SHA"
```

Render the published figure from the aggregate receipt and its digest. [Result and reader receipts](STANDARD_RESULT.md)

```sh
python -B plot_standard_contrast.py --receipt ropes-standard-contrast.safe.json \
  --receipt-sha256 235bfe3d868492bf5c551824505dd83c43d856c12f5f617b00fd27b04656ced9 \
  --output ropes-author-contrast
```
