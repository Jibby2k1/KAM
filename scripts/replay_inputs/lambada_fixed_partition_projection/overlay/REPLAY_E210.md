# Replay E210 on the registered GPU

`e210-fixed-partition-stage.tar.gz` contains an unchanged E207 stage plus the E210 protocol, split operator, runner, CPU fixture and launcher. The file `E210_STAGE.sha256` binds the new files and the inherited E207 tree. The launcher verifies all inherited E192 and E186 source commitments. The application needs the same authorized Llama model root and exact checkpoints as E207. The bundle contains no model bytes or native benchmark data.

The CPU fixture checks exact integer results under 288 combinations of partition coverage, edge dimensions and padded placement. Its independent FP32 discriminator gives `1.0` after left-associated addition and `0.0` under balanced addition. It also checks acceptance of a fast exact synthetic result and rejection for timing equality, changed PTX or numerical error beyond the registered tolerance. Re-run with `python3.11 -B split_cpu_fixture.py new-cpu-receipt.json` from an unpacked stage. The output includes the NumPy version. The supplied CPU receipt passed with the pinned local runtime. The CUDA canary checks the generated operations and compiled signatures separately. [Triton 3.4.0 JIT parameter behavior](https://github.com/triton-lang/triton/blob/v3.4.0/python/triton/runtime/jit.py) · [CUDA compiler fusion option](https://github.com/triton-lang/triton/blob/v3.4.0/third_party/nvidia/backend/compiler.py)

From a staging host with the existing authorized model path, the registered launcher accepts the unpacked stage directory, the model root, the hash of `E210_STAGE.sha256`, the protocol hash, and the CPU fixture hash in that order. The command reserves one Joel RTX PRO 6000 for at most 15 minutes. The application stops at 12 minutes or 80 GiB. The local stage ran no scheduler or GPU operation.

```bash
sbatch --chdir="$stage" --output="$stage/slurm-%j.out" \
  "$stage/e210_projection.sbatch" "$stage" "$model" "$lock" "$protocol" "$fixture"
```

`run-JOB/canary.json` is written before model loads. Three sealed `projection-*.json` files then report projection differences and exact repeats across all 27 generated cases. The untouched timing views include each physical shape under each of the three projection arms, separate preallocated stage attribution, independent packing and exact buffer sizes. The split implementation writes and reads 15,728,640 scratch bytes per compact launch, and 25,165,824 per native launch. The quoted quantities are the written and read size individually. The total logical scratch traffic is twice each quantity. Actual DRAM transactions may differ. `terminal.json` seals the case files and reports the numerical and timing gates independently.
