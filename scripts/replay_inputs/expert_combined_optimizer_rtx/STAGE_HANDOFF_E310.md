# E310 · E306 optimizer reproduction on RTX

The archive expands under `stage-v1/`. The full E306 manifest, all covered files and all six original L4 raw receipt files remain byte for byte. The verified L4 aggregate remains pinned. The new wrapper changes the expected device name to NVIDIA RTX PRO 6000 Blackwell Server Edition and adds its own result identity. It calls the unchanged E306 runtime validation, composed training, canary controls and exact width audit.

## CPU replay

Use Python with PyTorch and NumPy. The fixture regenerates the original L4 aggregate from its raw clock receipts and checks the RTX overlay, synthetic ratio arithmetic and refusal paths. The synthetic controls do not measure an RTX.

```sh
cd /absolute/path/to/stage-v1
shasum -a 256 -c E310_STAGE.sha256
shasum -a 256 -c E306_STAGE.sha256
export PYTHONPATH="$PWD:$PWD/scripts"
python -B fixture_e310.py --scratch /path/to/existing/scratch | diff -u generated-e310-fixture.json -
```

## Physical RTX

Use the Joel allocation and a fresh stage/output parent. Pass the independent E310 manifest digest. Submit the one-GPU canary first. The pinned PyTorch, CUDA, Triton, cuBLAS and precision settings remain the same as E306.

```sh
stage=/absolute/path/to/stage-v1
out=/absolute/path/to/fresh-output-parent
manifest=OUTER_MANIFEST_SHA256

sbatch --parsable --output="$out/canary-%j.out" "$stage/e310_canary.sbatch" "$stage" "$out" "$manifest"
```

After the canary completes and seals exact, pass its terminal and digest to the two timing slots.

```sh
canary="$out/canary-CANARY_JOB_ID/terminal.json"
canary_pin=$(sha256sum "$canary" | cut -d' ' -f1)
sbatch --parsable --output="$out/seed-%A-%a.out" "$stage/e310_graph.sbatch" \
  "$stage" "$out" "$manifest" "$canary" "$canary_pin"
```

Collect the two terminal and aggregate or stop records. Run the independent comparative reducer.

```sh
cd "$stage"
export PYTHONPATH="$stage:$stage/scripts"
slot0="$out/run-ARRAY_JOB_ID-0/terminal.json"
slot1="$out/run-ARRAY_JOB_ID-1/terminal.json"
python -B collect_e310.py --canary-seal "$canary" "$canary_pin" \
  --terminal "$slot0" "$(sha256sum "$slot0" | cut -d' ' -f1)" \
  --terminal "$slot1" "$(sha256sum "$slot1" | cut -d' ' -f1)" \
  --output "$out/verified-e310.json"
```

A stopped canary can be collected with only `--canary-seal` and `--output`. A stopped seed withholds paired ratios. An exact practical miss closes the RTX branch and retains descriptive measurements. The L4 outcome remains pinned. A successful comparison authenticates shared generated tape hashes, audits each device against its own stock lane, and reports matched within-device ratios and descriptive device-to-device ratios. Cross-device equality of model outputs, gradients and state is outside the registered measurement.
