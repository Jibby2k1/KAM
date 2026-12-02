# E298 · Generated terminal-position optimizer replay

The source archive expands under the top-level directory `stage-v1/`. The frozen prospective protocol and the owner-authored terminal kernels and fixture are preserved byte for byte. The source closure authenticates the E265 and E292 source manifests, exact generated releases, and the terminal CPU fixture. No native data, learned weights, raw routes, logits, optimizer states, or per-example cotangents are included.

The physical and indexed variants bind the owner-specified objective only inside the source-pinned E265 optimizer step at the registered batch and width. The original fixed adjoint handles the earlier bank in both candidates and the E292 comparator. The independent untimed observer uses stock advanced indexing and its native adjoint, retaining snapshots of the actual two gather cotangents in its own graph. Every audited point checks exact model state and route order, verifies registered candidate metadata and stock cotangent layout, and inspects the omitted FP32 magnitude bits outside all clocks. A nonzero omitted magnitude blocks interpretation even if paired outputs happen to match. Signed zeros remain distinct in the diagnostic counts and both signs have zero magnitude.

The primary timing statistic is the ratio of separately computed median block times in each seed at each width. The paired median block ratio, delta, and both clocks are also reported. The practical decision uses wall ratios against fixed and E292 `drop_last` independently. Stock and the widened-dot architecture are descriptive comparators. Allocator reports include the full task and width peaks. Each capture increment subtracts that lane's immediate pre-capture allocated baseline from its own capture-window high-water mark. Disclose reserved bytes as absolute peaks. The E265 cuBLAS workspace and TF32 setting remain pinned, and the global PyTorch deterministic-algorithms switch is false as in E265.

## CPU replay

Use the intended CPU scratch directory and Python with PyTorch and NumPy. The supplied runner fixture was checked with CPU PyTorch 2.10.0.

```sh
cd /absolute/path/to/stage-v1
shasum -a 256 -c E298_STAGE.sha256
export PYTHONPATH="$PWD:$PWD/scripts"
python -B fixture_e298.py | diff -u generated-fixture.json -
python -B fixture_runner_e298.py --scratch /path/to/existing/scratch | diff -u generated-runner-fixture.json -
```

## Registered L4

Stage into a fresh directory. Use an existing fresh output parent. Launch the one-GPU canary before the seed array and retain its exact terminal and aggregate seals. The supplied wrappers use the non-Bala `uf-dsi` allocation and permit two concurrent seed slots.

```sh
stage=/absolute/path/to/stage-v1
out=/absolute/path/to/fresh-output-parent
manifest=OUTER_MANIFEST_SHA256

sbatch --parsable --output="$out/canary-%j.out" "$stage/e298_canary.sbatch" "$stage" "$out" "$manifest"
```

After the canary completes and seals exact, submit the matched slots.

```sh
canary="$out/canary-CANARY_JOB_ID/terminal.json"
canary_pin=$(sha256sum "$canary" | cut -d' ' -f1)
sbatch --parsable --output="$out/seed-%A-%a.out" "$stage/e298_graph.sbatch" \
  "$stage" "$out" "$manifest" "$canary" "$canary_pin"
```

The seed runners independently verify the canary seal, registered generated operator fixture, and two full-shape early histories before timing. Collect their terminal and referenced aggregate or stop files for the independent replay.

```sh
cd "$stage"
export PYTHONPATH="$stage:$stage/scripts"
slot0="$out/run-ARRAY_JOB_ID-0/terminal.json"
slot1="$out/run-ARRAY_JOB_ID-1/terminal.json"
python -B collect_e298.py --canary-seal "$canary" "$canary_pin" \
  --terminal "$slot0" "$(sha256sum "$slot0" | cut -d' ' -f1)" \
  --terminal "$slot1" "$(sha256sum "$slot1" | cut -d' ' -f1)" \
  --output "$out/verified-e298.json"
```

A missing terminal blocks aggregate replay. A sealed stop withholds paired timing. An exact completed pair can still miss either practical comparator, and its measured clocks remain eligible for descriptive release.
