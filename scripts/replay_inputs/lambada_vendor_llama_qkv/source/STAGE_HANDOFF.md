# E230 staged replay

Place the source-only archive in a fresh stage, extract it, and confirm its stage manifest digest out of band. The original E192 generated-only stage is extracted and checked separately by the batch wrapper. The untouched model root must be the same registered HPG wrapper root used by E192/E207/E212, including its frozen origin, model manifest, model symlink and existing code/library paths.

```sh
sha256sum -c E230_STAGE.sha256
sha256sum -c DESIGN.sha256
sbatch "$stage/e230_qkv.sbatch" "$stage" "$registered_model_root" "$existing_output_parent" "$stage_manifest_sha256"
```

The separate output parent receives one private fresh `e230-qkv-<job-id>` subdirectory. It holds the compiler/linker record, exact CPU fixture replay, runtime/descriptor admission checkpoints, terminal aggregate, independently checked summary and process status. A runtime or descriptor stop can occur before checkpoint access. A numerical fidelity miss can still produce a verified receipt with the exactness gates set false. The stock environment is intentionally started with only the inherited PyTorch module. The linked CUDA module must be identical in bytes to the stock process's pre-existing runtime/cuBLASLt bindings. ABI validation and actual GPU runs remain HPG-side.

The local build checks used the pinned Python 3.11 CPU stack, E192's existing generated Llama fixture, a scalar independent E230 synthetic arithmetic fixture, a denominator and timing verifier fixture, shell syntax and warnings-as-errors host syntax against CUDA interface declarations. This machine has no NVIDIA compiler or CUDA GPU, so the real NVIDIA headers, linker, dynamic loader and pointer execution are checked by the batch.
