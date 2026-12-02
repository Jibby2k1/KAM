# E198 generated BF16 projection flag replay

This isolated stage inherits the unchanged E192 stage. `PROTOCOL_E198.md` has the hypotheses, exact layout and timing gates, and pinned release documentation for the backend flag. No native input can be supplied to this runner.

On the pinned HPG runtime after extraction into a new directory:

```sh
stage_sha=$(sha256sum "$stage/E198_STAGE.sha256" | cut -c1-64)
protocol_sha=$(sha256sum "$stage/PROTOCOL_E198.md" | cut -c1-64)
fixture_sha=$(sha256sum "$stage/reduction-cpu-fixture.json" | cut -c1-64)
sbatch "$stage/reduction_e198.sbatch" "$stage" "$model_root" "$stage_sha" "$protocol_sha" "$fixture_sha"
```

The launcher checks the externally supplied stage manifest and both inherited E192/E186 source manifests before running the three checkpoints serially. Result files are `run-$SLURM_JOB_ID/terminal.json` and exactly three `flag-*.json` packages of projection counts and timing. Use the sealed terminal hash to validate and summarize.

```sh
python -B summarize_reduction.py --run "$run" --terminal-sha "$terminal_sha" --output "$safe_summary"
```

The CPU canary uses generated tiny Llama and the same 27 logical architecture/seed/view combinations. It verifies the flag getter, exception-safe and nested restoration, prepared visible-row parity, 972 exact same-layout repeat checks, and 486 equal cross-flag layout checks on a CPU. The local canary used torch 2.10.0, Transformers 5.14.0 and Python 3.11. The CUDA test uses torch 2.8.0+cu128. GPU behavior and precision cannot be inferred from the CPU fixture.

```sh
python -B fixture_reduction.py --output fresh-cpu-fixture.json
cmp fresh-cpu-fixture.json reduction-cpu-fixture.json
```
