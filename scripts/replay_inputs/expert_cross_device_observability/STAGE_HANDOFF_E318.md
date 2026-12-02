# E318 source-only stage

This stage contains the frozen E318 protocol and an unchanged copy of the registered E310 source closure, which includes all E306 bytes. The wrapper verifies both original source manifests before running. The historical receipt contains aggregate results only. E318 has no physical result yet.

## Local verification

From the bundle directory, verify E318_STAGE.sha256 against the externally supplied digest and run the parser and structural replays.

```sh
shasum -a 256 -c E318_STAGE.sha256
python3 -B fixture_parser_e318.py
python3 -B fixture_schedule_e318.py
python3 -B -c 'from run_e318 import authority; authority()'
```

The schedule fixture exercises tape offsets, both tested shapes and seeds, all three profiling anchors, matched short clocks, the exact endpoint set and the independently detached complete canary block. It uses mock lanes. The physical canary tests the generated same-symbol CUDA graph, numerical parity from independently rebuilt Torch lanes, and the device-scope requirements on the actual capture. The parser fixture covers missing, duplicate and mirrored markers, scope escape, overlap, missing copies and ambiguous same-name kernels.

## Physical canary phases

Use the original E306 non-Bala L4 or E310 RTX PRO 6000 admission in a registered allocation. The E306 and E310 environment scripts load the same original Torch module and set the deterministic workspace and experiment environment. Use the original upstream manifest pin when sourcing the matching environment helper. Use an absolute bundle path and an existing, writable receipt directory. Each output path below must be new. Commands use a fresh Python process per phase.

```sh
bundle=/absolute/extracted/stage-v1
receipt_root=/absolute/existing/new-receipt-root
device=L4
source "$bundle/inherited/e306_env.sh" "$bundle/inherited" "$receipt_root" \
  d50bb3714639d6547b93368f0e6134281e10b07d31eb53bb3434044cdf40c77c

python -B "$bundle/run_e318.py" --device "$device" --phase native-clean --canary \
  --output "$receipt_root/native-canary"
native_canary="$receipt_root/native-canary/terminal.json"
native_canary_pin=$(sha256sum "$native_canary" | cut -d' ' -f1)

python -B "$bundle/run_e318.py" --device "$device" --phase canary-clocks --canary \
  --native-canary "$native_canary" "$native_canary_pin" --output "$receipt_root/clock-canary"
clock_canary="$receipt_root/clock-canary/terminal.json"
clock_canary_pin=$(sha256sum "$clock_canary" | cut -d' ' -f1)

python -B "$bundle/run_e318.py" --device "$device" --phase profile --canary \
  --native-canary "$native_canary" "$native_canary_pin" \
  --clock-canary "$clock_canary" "$clock_canary_pin" --output "$receipt_root/profile-canary"
```

For RTX set `device=RTX` and use `e310_env.sh` with E310_STAGE.sha256 digest `e9c950cf5c25e427f41ff30598e15985b5811d0da8e3ffe006a72611a13d31ad`. The frozen CUDA exactness canary is run before the separate six-arm complete timing block at each width. The profile canary uses the first registered anchor, both widths and all three profile arms.

Kineto must expose graph-launch correlation, each resident input and label copy, and stable distinct node IDs for the generated pair of different grids that share a symbol. Profile canary receipts report `profile-canary-scope-withheld` when any required link or unique composed kernel is unavailable. An exact detached-clock receipt remains independently usable. Even a canary with valid trace scope can leave most application kernel time unclassified. The fixed branch's shared fold name and generic memory/decoder names have no qualified site map in this stage. Carry those durations as unclassified and withhold complete numerical attribution below the frozen 90% coverage gate.

## Matched seed phases

Use both fixed slots on each admitted device. The original native script produces all six full clean clocks with its original exactness and decision gates. The profile phase consumes its sealed clean receipt and independently recreates each arm/window from the same seed, with three eager updates, 16 early checks, the original block endpoints and the window end checked alongside pristine state.

```sh
slot=0
python -B "$bundle/run_e318.py" --device "$device" --phase native-clean --slot "$slot" \
  --native-canary "$native_canary" "$native_canary_pin" --output "$receipt_root/native-$slot"
native_seed="$receipt_root/native-$slot/terminal.json"
native_seed_pin=$(sha256sum "$native_seed" | cut -d' ' -f1)
profile_canary="$receipt_root/profile-canary/terminal.json"
profile_canary_pin=$(sha256sum "$profile_canary" | cut -d' ' -f1)

python -B "$bundle/run_e318.py" --device "$device" --phase profile --slot "$slot" \
  --native-canary "$native_canary" "$native_canary_pin" --native-seed "$native_seed" "$native_seed_pin" \
  --clock-canary "$clock_canary" "$clock_canary_pin" --profile-canary "$profile_canary" "$profile_canary_pin" \
  --output "$receipt_root/profile-$slot"
```

For collection, pass two `--native-canary DEVICE TERMINAL SHA256` arguments, four `--native-seed DEVICE SLOT TERMINAL SHA256` arguments and any admitted `--profile DEVICE SLOT TERMINAL SHA256` arguments to `collect_e318.py --output NEW_JSON`. The collector independently replays both clocks directly from the untouched trainer's 12 raw block summaries and keeps original and fresh clocks separate. The profile parser reports linked kernel families, separate staging, active interval union, and overlap and idle within the observed device span. Skew-gated cells retain counts and short clock diagnostics. Raw traces remain in a temporary directory and are deleted before sealing the aggregate. These process boundaries and seals preserve clean clocks even if later profile admission fails.
