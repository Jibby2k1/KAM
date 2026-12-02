# E372 custodian handoff

The package is generated source only. There were no cluster actions, remote trace reads or network acquisitions during preparation.

Use the manifest pin supplied with the archive. First use an approved CPU shell with the exact site module and a fresh private output directory. This compiles native code but uses no GPU.

```bash
sha256sum -c E372_STAGE.sha256
python3 -B fixture_e372.py
bash stage_e372.sh preflight "$e372_manifest_sha" clone128 "$fresh_owner_cpu_dir"
```

Review the CPU `aggregate.json` and the independent `toolchain.safe.json` before deciding on a physical run. The optional NVIDIA sample scan reports markers and digests only. To justify decoding a future resource callback, inspect the actual shipped sample against the installed header where available. The current E372 code uses exact CUDA graph queries and counts callback types without interpreting their payload.

If the CPU preflight passes and the one-shot literal clone ID question remains worth resolving, use one reserved L4 for at most six minutes. The following stage binds the exact prior toolchain and recompiles through the same mode.

```bash
e372_cpu_pin=$(sha256sum "$fresh_owner_cpu_dir/aggregate.json" | cut -d' ' -f1)
bash stage_e372.sh physical "$e372_manifest_sha" clone128 "$fresh_owner_gpu_dir" \
  "$fresh_owner_cpu_dir/aggregate.json" "$e372_cpu_pin"
```

Only `aggregate.json` and `toolchain.safe.json` are scoped for transfer. Keep generated raw IDs, local logs, source samples and trace clocks in owner custody. A registered source miss stops without retrying new clone strategies. Prior results remain immutable.

The exact `fields134` alternative uses the same command structure and its own new preflight, source/driver compatibility and toolchain commitments. HPG currently has no CUDA 13.4 module, so it stays closed. The physical runner never falls back between modes. This workstation lacks a CUDA compiler and card, so only the host oracle and generated tests were physically checked here.
