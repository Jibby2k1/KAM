# E306 · Generated composed-adjoint optimizer replay

The archive expands under `stage-v1/`. It preserves the frozen protocol, original E265 runtime and numerical operations, and the exact E294 and E298 kernels and guards. The source closure authenticates the two predecessor complete generated optimizer results and their common E265 baseline. Each registered width compares native stock, both-bank stable int64, both-bank tiled, stable earlier plus indexed final, tiled earlier plus indexed final, and widened dot. Stock repeat and the independent native-adjoint observer are untimed. Only the owner-authorized terminal-position objective can arm the composition. Other sites, objectives, widths and layouts have explicit native fallback checks.

The observer compares both original layouts and sees live earlier-bank gradients and zero magnitudes at omitted final-bank positions. The complete bit audit includes the genuine three eager updates, first 16 captured updates and all block endpoints. Each capture allocation increment uses the immediate allocated baseline for that lane, and the width/task reports retain absolute allocated and reserved peaks across all lane and timing windows. Task timing includes input and label staging plus the full optimizer step. The E265 deterministic cuBLAS workspace and stock-repeat checks remain in force.

For each measured width, practical savings use a ratio of separately computed medians against the stable int64 baseline and both constituent variants, with individual block-tail checks. The widened-dot wall equivalence decision separately uses the paired median ratio and p95 ratio. The release reports fixed and composed median and p95 budgets relative to widened dot. The fraction of the gap closed is defined only when the original fixed median or p95 exceeded the corresponding dot result. Exact measurements remain available if the practical branch closes.

## Separate CPU canary

Use PyTorch and NumPy on CPU. The included fixture was checked under PyTorch 2.10.0 and contains only generated controls. It authenticates input sources, handles the two full registered shapes, checks all eight lanes in eager mode and exercises receipt refusal and separate comparator decisions.

```sh
cd /absolute/path/to/stage-v1
shasum -a 256 -c E306_STAGE.sha256
export PYTHONPATH="$PWD:$PWD/scripts"
python -B fixture_e306.py --scratch /path/to/existing/scratch | diff -u generated-e306-fixture.json -
```

## Registered L4

Use an existing fresh output parent and the independent manifest digest from the source handoff. Launch the one-GPU canary before the seed array. The canary checks the unchanged tiled and terminal fixtures, composed fallbacks and full-shape early histories.

```sh
stage=/absolute/path/to/stage-v1
out=/absolute/path/to/fresh-output-parent
manifest=OUTER_MANIFEST_SHA256

sbatch --parsable --output="$out/canary-%j.out" "$stage/e306_canary.sbatch" "$stage" "$out" "$manifest"
```

After the canary completes and seals exact, launch the two fresh slots using their common canary seal.

```sh
canary="$out/canary-CANARY_JOB_ID/terminal.json"
canary_pin=$(sha256sum "$canary" | cut -d' ' -f1)
sbatch --parsable --output="$out/seed-%A-%a.out" "$stage/e306_graph.sbatch" \
  "$stage" "$out" "$manifest" "$canary" "$canary_pin"
```

Verify both terminal seals and their referenced aggregate or stop files independently.

```sh
cd "$stage"
export PYTHONPATH="$stage:$stage/scripts"
slot0="$out/run-ARRAY_JOB_ID-0/terminal.json"
slot1="$out/run-ARRAY_JOB_ID-1/terminal.json"
python -B collect_e306.py --canary-seal "$canary" "$canary_pin" \
  --terminal "$slot0" "$(sha256sum "$slot0" | cut -d' ' -f1)" \
  --terminal "$slot1" "$(sha256sum "$slot1" | cut -d' ' -f1)" \
  --output "$out/verified-e306.json"
```

A stop or missing canary/seed terminal blocks release of paired clocks. A verified practical miss closes the tested compositor branch without discarding its exact captured results. All observations and clocks use generated resident tapes. No native examples, model checkpoints, raw predictions, route tensors or optimizer states are included.
