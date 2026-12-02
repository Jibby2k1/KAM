# E202 generated end-to-end compaction guardrail replay

The exact E198, E192 and E186 source manifests are preserved. The new stage adds a generated fidelity and conditional timing path. [Protocol and passing thresholds](PROTOCOL_E202.md)

```sh
stage_sha=$(sha256sum "$stage/E202_STAGE.sha256" | cut -c1-64)
protocol_sha=$(sha256sum "$stage/PROTOCOL_E202.md" | cut -c1-64)
fixture_sha=$(sha256sum "$stage/compaction-flag-cpu-fixture.json" | cut -c1-64)
sbatch "$stage/compaction_flag_e202.sbatch" "$stage" "$model_root" "$stage_sha" "$protocol_sha" "$fixture_sha"
```

Use the same original segregated model root as E192 and E198. The Slurm wrapper checks the externally supplied E202 manifest and all three inherited manifests before importing torch. The process never accepts a native input path. It emits three `fidelity-*.json` packages, a `fidelity-gate.json`, and a terminal receipt. It emits three `timing-*.json` packages only after all structural and practical gates pass. Timing compares four arms across exactly the 27 generated fidelity setups. Audit hooks and debugging mutations stay outside timing.

```sh
python -B summarize_compaction_flag.py --run "$run" --terminal-sha "$terminal_sha" --output "$safe_summary"
```

The CPU canary independently verifies public generated arithmetic and masks on a tiny model. It checks 27 balance schedules and both eligible and rejected timing conditions using no performance measurement. It ran on torch 2.10.0 and Transformers 5.14.0. A CPU check cannot predict the production CUDA reduction flag's behavior.

```sh
python -B fixture_compaction_flag.py --output fresh-cpu-fixture.json
cmp fresh-cpu-fixture.json compaction-flag-cpu-fixture.json
```
