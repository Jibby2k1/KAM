# E294 · Generated staged replay

The prospective protocol is preserved byte for byte. This bundle authenticates the original E265 stage and complete aggregate, and the original E279 operator source and successful isolated aggregate. It contains generated fixtures, aggregate parent receipts and source. No native data, routes, logits, checkpoints or optimizer tensors are bundled.

The CUDA run inherits the E265 runner's deterministic cuBLAS workspace, BF16 autocast, disabled TF32, FP32 master weights, fused capturable AdamW and original stock repeat. E265's global PyTorch deterministic-algorithms switch is false. Both inherited stock-repeat and tiled parity must pass at all registered points. Each reported memory peak is an absolute PyTorch process peak covering the resident input tape and all five lanes for that width. The release measures no incremental allocation. Throughput divides the common number of examples or sequence positions by the sum of equal-sized timed block durations. The p95 values concern eight block means per arm and are descriptive within the fixed seeds.

## CPU replay

Use a CPU environment with PyTorch and NumPy. The frozen fixture was generated with PyTorch 2.10.0 on CPU. It checks full registered shapes at the three eager ages, the order-sensitive portable fold, fallback topology and independent aggregate logic with synthetic clocks.

```sh
cd /path/to/stage-v1
shasum -a 256 -c E294_STAGE.sha256
export PYTHONPATH="$PWD:$PWD/scripts"
python -B fixture_e294.py --scratch /path/to/existing/scratch > /tmp/e294-local.json
diff -u generated-e294-fixture.json /tmp/e294-local.json
```

## Registered L4

Use a fresh stage and existing fresh output parent. Copy only this source archive to the stage. Pin the outer manifest from the source handoff, and wait for the separately sealed canary before issuing the array. Use the non-Bala allocation in the supplied scripts.

```sh
stage=/absolute/path/to/stage-v1
out=/absolute/path/to/fresh-output-parent
manifest=OUTER_MANIFEST_SHA256

sbatch --parsable --output="$out/canary-%j.out" "$stage/e294_canary.sbatch" "$stage" "$out" "$manifest"
```

When the canary scheduler job completes, verify and pass its terminal digest.

```sh
canary="$out/canary-CANARY_JOB_ID/terminal.json"
canary_pin=$(sha256sum "$canary" | cut -d' ' -f1)
sbatch --parsable --output="$out/seed-%A-%a.out" "$stage/e294_graph.sbatch" \
  "$stage" "$out" "$manifest" "$canary" "$canary_pin"
```

The array jobs require the canary's exact terminal and independently reconstruct its two generated tape digests before fitting or timing. After both seed jobs return their terminal records, collect the two seal files and their referenced aggregate or stop files and run the independent replay in the pinned environment.

```sh
cd "$stage"
export PYTHONPATH="$stage:$stage/scripts"
slot0="$out/run-ARRAY_JOB_ID-0/terminal.json"
slot1="$out/run-ARRAY_JOB_ID-1/terminal.json"
python -B verify_e294.py --canary-seal "$canary" "$canary_pin" \
  --terminal "$slot0" "$(sha256sum "$slot0" | cut -d' ' -f1)" \
  --terminal "$slot1" "$(sha256sum "$slot1" | cut -d' ' -f1)" \
  --output "$out/verified-e294.json"
```

A missing terminal prevents aggregate replay. A sealed stop withholds all timing from the paired release. A completed exact seed can produce a practical speed miss. The independent verifier evaluates both comparisons and the T1 equivalence gate from the raw synchronized block means.
