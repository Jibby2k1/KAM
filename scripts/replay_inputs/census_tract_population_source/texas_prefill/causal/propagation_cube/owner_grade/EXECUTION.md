# Independent Texas three-region owner grade

The grade checks the original propagation and prompt/bridge partition artifacts before reading the new three-region workers. The three native manifests and all nine receipt-tape pairs must authenticate. The two older grades use the exact same anonymous county, menu, edge and direction assignments. The owner independently checks the six old scalar endpoints for each current trajectory. It then opens the already registered orientation for these repeated counties, grades the new eight-corner cube and writes one safe aggregate. Earlier held roles are outside this stage.

## Generated checks

Put the frozen partition and propagation owner-grade directories on `PYTHONPATH` and run `python -BWerror fixture_grade_cube.py`. The fixtures keep all 864 invented signed edges on 24 counties, verify the A/P/B interaction signs and strict equivalence boundaries, and reject invalid protected receipt digests, old score anchors and zero-dose identities. They also check that the target and nontarget lanes share the same previous 518-switch denominator.

## Owner-only CPU invocation

Stage the exact independently pinned grade source in an owner-only directory named `kam_texas_cube_owner_grade_v1.*` directly under the UF-DSI project root. Submit from that physical directory. The wrapper authenticates the exact CUDA native stage and both older owner and native manifests, loads the approved CPU runtime and runs the invented fixture before executing the grade. Use completed native task IDs from scheduler accounting and independently attested safe worker digests. Both previous grade files are public-safe byte copies in the native cube stage. Both predecessor worker roots remain protected on the compute service.

```sh
sbatch --account=uf-dsi --qos=uf-dsi --partition=hpg-default \
  --cpus-per-task=2 --mem=16G --time=00:20:00 \
  --output=logs/cube-grade-%j.out --error=logs/cube-grade-%j.err \
  grade_cube.sbatch "$WRAPPER_SHA256" "$GRADE_SHA256" "$ARRAY_JOB" "$ARRAY_ACCOUNT" "$NATIVE_STAGE" \
  0 "$RAW0" "$SAFE0" 1 "$RAW1" "$SAFE1" 2 "$RAW2" "$SAFE2"
```

The wrapper uses the following direct invocation after setting the frozen imports and verifying their hashes.

```sh
python -BWerror grade_cube.py \
  --protocol "$NATIVE_STAGE/PROSPECT.md" \
  --grade-stage-manifest "$GRADE_STAGE/SOURCE.sha256" --grade-stage-sha256 "$GRADE_SHA256" \
  --native-stage-manifest "$NATIVE_STAGE/SOURCE.sha256" --native-stage-sha256 "$NATIVE_SHA256" \
  --issuance "$ORIGINAL_ISSUANCE" --wire "$ORIGINAL_WIRE" --orientation "$ORIGINAL_ORIENTATION" \
  --model-root "$REGISTERED_MODEL_ROOT" --native-helper "$REGISTERED_NATIVE_HELPER" \
  --worker-root "$NATIVE_STAGE/results" \
  --propagation-grade "$NATIVE_STAGE/prior-propagation-grade.safe.json" \
  --propagation-worker-root "$ORIGINAL_PROPAGATION_STAGE/results" \
  --partition-grade "$NATIVE_STAGE/prior-partition-grade.safe.json" \
  --partition-worker-root "$ORIGINAL_PARTITION_STAGE/results" \
  --array-job "$ARRAY_JOB" --worker-account "$ARRAY_ACCOUNT" \
  --worker 0 "$RAW0" "$SAFE0" --worker 1 "$RAW1" "$SAFE1" --worker 2 "$RAW2" "$SAFE2" \
  --out "$GRADE_STAGE/results/cube-grade-$SLURM_JOB_ID.safe.json"
```

The CPU runtime uses `hpg-default` and account `uf-dsi`. Native accounting must show a completed non-Bala RTX task for each shard. Expected new totals are 29,376 core forwards, 48 support forwards and 12 head-only replays. The completed grade exports raw corner margin means, exact two-way outcomes and signed directional counts, the eight simultaneous effects and six material/equivalence decisions. Only that aggregate leaves the owner stage.
