# E312 · Varying final-bank position masks

The source-only archive expands under `stage-v1/`. It preserves the frozen protocol, E067 and E065 proofs, E306 source closure, and the original FP32 fold. The stage adds a generated tape admission, a fixed-shape Torch descriptor and gather, a paired optimizer runner, and an independent collector. It does not include trained models or generated tape contents.

A private admission validates every target, exact original-slot descriptor and capacity before any optimizer call. Each resident frame is bound by identity to that admission. The captured objective and device builder consume the same staged target. The parity audit confirms the actual compact backward branch at eager execution and graph construction using metadata only. Staged prepared lists are checked against the target and their copies are timed with the optimizer. Their CPU construction is measured separately. Those prepared clocks are diagnostic and cannot satisfy the engineering gate. The bridge uses the inherited final-row cross-entropy and a static final-row descriptor. The earlier bank stays on the full path.

The task reserves 8 GiB of PyTorch allocator headroom for all resident lanes and tapes, with application limits of 360 seconds for the canary and 780 seconds for each timed seed. The Slurm wrappers request one non-Bala L4 each and at most two concurrent timed slots.

## CPU verification

Use Python with PyTorch and NumPy. The packaged CPU eager fixture was measured on PyTorch 2.10.0. Its synthetic clock and seal checks exercise refusal logic without GPU execution.

```sh
cd /absolute/path/to/stage-v1
shasum -a 256 -c E312_STAGE.sha256
export PYTHONPATH="$PWD:$PWD/scripts"
python -B fixture_e312.py --scratch /path/to/existing/scratch | diff -u generated-e312-fixture.json -
```

The tiny independent fixture covers all 64 masks on six rows, cancellation changing from 0 to 1 when original encounter order is reversed, a retained subnormal of bit pattern 1, both zero signs, an omitted nonzero-subnormal failure witness and stable sentinel exclusion. Full-width fallbacks verify original advanced-index forward and adjoint bits for missing/wrong provenance and wrong site before any optimizer state or model parameter changes. The fixture also checks higher-order and noncontiguous fallbacks on their own native layouts, and refuses forged frames, stale descriptors and an altered cross-token suffix before optimization.

## Physical canary and timing

Authenticate the E312 manifest against the independently supplied digest. Use an existing fresh output parent. Submit the one-device canary first and wait for its exact seal.

```sh
stage=/absolute/path/to/stage-v1
out=/absolute/path/to/fresh-output-parent
manifest=OUTER_MANIFEST_SHA256

sbatch --parsable --output="$out/canary-%j.out" "$stage/e312_canary.sbatch" "$stage" "$out" "$manifest"
```

After an exact seal, run the matched pair.

```sh
canary="$out/canary-CANARY_JOB_ID/terminal.json"
canary_pin=$(sha256sum "$canary" | cut -d' ' -f1)
sbatch --parsable --output="$out/seed-%A-%a.out" "$stage/e312_graph.sbatch" \
  "$stage" "$out" "$manifest" "$canary" "$canary_pin"
```

Collect the sealed terminal and referenced aggregate or stop records. Run the independent reducer using compatible PyTorch and NumPy. It regenerates the shared latent Markov tapes, labels and descriptors; verifies all audit points, allocator arithmetic and clocks; and demands the same winning all-in sparse band at both widths and seeds.

```sh
cd "$stage"
export PYTHONPATH="$stage:$stage/scripts"
slot0="$out/run-ARRAY_JOB_ID-0/terminal.json"
slot1="$out/run-ARRAY_JOB_ID-1/terminal.json"
python -B collect_e312.py --canary-seal "$canary" "$canary_pin" \
  --terminal "$slot0" "$(sha256sum "$slot0" | cut -d' ' -f1)" \
  --terminal "$slot1" "$(sha256sum "$slot1" | cut -d' ' -f1)" \
  --output "$out/verified-e312.json"
```

A stopped canary can be collected using only `--canary-seal` and `--output`. A stopped seed withholds paired clocks. An exact practical miss retains diagnostics and closes the registered no-new-kernel screen. The full-shape CPU receipt does not qualify graph capture or speed. Those decisions require the physical canary and the registered timed pair.
