# E249 independent fit audit, held release, and aggregate

The stage pins E249 source qualification `02cbad09e842e0307fa3e2a61a53b1a33310d632f37e5b15307608a0f07ee14f`, accepted E243 fit config, E249 fit stage and the separate operator-authenticated E243 generated-only receipt. Each job verifies the stage lock. Check terminal Slurm accounting for exactly three completed fit seeds before scheduling audit. The stage has no access-based fallback or unsealed held scorer. Use absolute arguments and fresh private output paths under UF DSI custody.

```sh
common=("$held_stage" "$E249_HELD_STAGE_SHA" "$source_receipt" "$generated_receipt" "$E243_GENERATED_RECEIPT_SHA")
sbatch "$held_stage/e249_fit_audit.sbatch" "${common[@]}" "$fit_root" "$fit_only" "$fit_release_json"
```

The CPU audit accepts only fit data and logs. It rederives each fixed seed model initialization with the pinned historical Python tree and PyTorch, all matched ordered raw training prefix digests, seven exact AdamW checkpoint ages in all nine fits with no overlap in artifact naming, and time-bracket eligibility from the synchronized intervals themselves. It verifies every required physical serializer and all nine arms. A valid matched-time run checks the last regular boundary at or below 60 seconds, the following strictly-above boundary, legal [58,60] endpoints, and at most 2 seconds spread. A documented failed matched-time endpoint still permits the independently complete fixed-exposure comparison. The fit seal is owner-only with aggregate development summaries, optimizer-age/throughput/clock evidence and hashes. It contains no held text or case-level score.

```sh
sbatch "$held_stage/e249_role_release.sbatch" "${common[@]}" \
  "$fit_release_json" "$E249_FIT_RELEASE_SHA" "$private_held_plan" "$pinned_archive" "$held_wire_dir"
```

Only the source custodian's release job receives the plan or original shard. Confirm audit job success and exact release SHA before submission. The release authenticates the complete fit seal before opening either held source path, then verifies exact candidate archive SHA and length, all 256 distinct aligned article coordinates, and each expected window SHA. It writes a private exact 256×129 packed byte array and digest. If the loaded torch environment lacks an approved PyArrow, supply as final argument an authorized interpreter with both packages, or load the same authorized local PyArrow dependency in the normal module runtime. Raw roles stay in custody.

```sh
sbatch "$held_stage/e249_held_score.sbatch" "${common[@]}" \
  "$fit_release_json" "$E249_FIT_RELEASE_SHA" "$held_wire_receipt" "$E249_WIRE_RECEIPT_SHA" \
  "$fit_root" "$held_aggregate_json"
```

After successful release and exact receipt authentication, one UF DSI L4 loads only attested fixed data and eligible fixed time snapshots. Each scores all 256 held articles with equal forward shapes, BF16/Flash and complete 128 labels per article. The aggregate has nats/byte, byte perplexity, bits/byte, byte accuracy, seed effects, shared 8,192 paired-article bootstrap draws conditional on the three fixed seeds, and separate matched-exposure/timing endpoints. Primary full-key fixed-data gain requires +0.005, lower interval above zero, and ≥2 positive seeds. The same gate applies to key-first at matched time. Noninferiority to full key requires the paired key-first excess-loss upper endpoint ≤0.003 at matched time. The historical +0.010 threshold is descriptive. If any seed fails time matching, both equal-time decisions remain unavailable and no optional endpoint is scored. The only output from the GPU job is a single aggregate without source IDs, byte rows, article outcomes or weights.

The serialized optimizer, offset, clock and statistics fixtures passed on generated examples. The original E249 held and model files remained unopened during stage preparation. The prospective workload limits are 18m one CPU for audit, 12m one CPU for release, and 10m one L4 for held scoring, with an 8-minute in-script scoring guard. No Bala allocation.
