# E212 · Observe how stock BF16 projection kernels change

On the same generated RTX inputs, the CUDA profiler observes one GEMM and one cuBLASLt split-K reduction operation in each of **108** separate capture windows. All 54 duplicate name-count checks pass. The prepared inputs preserve the same flattened active rows across widths. The two width-64 controls launch the same kernels and differ only in placement or dead carrier values. [Authenticated trace](receipts/terminal.json)

| Stock projection | Width 40 | Width 64 |
| --- | --- | --- |
| Q, default | Same 128×128 GEMM and BF16-input reduction at either width | Same as width 40 |
| K/V, default | 64×64 GEMM and FP32-input reduction | 128×64 GEMM and BF16-input reduction |
| Q, reduced-precision reductions disabled | Same 128×128 GEMM and FP32-input reduction at either width | Same as width 40 |
| K/V, reduced-precision reductions disabled | 64×64 GEMM and FP32-input reduction | 128×64 GEMM and FP32-input reduction |

The reduction input type comes from the observed kernel signature. The unchanged GEMM tile difference accompanies residual K/V drift. In these three untouched-model views, width-only K mismatches fall from **106,430 to 136** and V mismatches from **226,855 to 727**. Q stays exact across width in each flag setting. The dispatch record identifies specific kernel names and numerical differences. Algorithm IDs, dispatch descriptors, contraction and causal attribution of the remaining error are separate questions. [Source shape and flags](overlay/VENDOR_DISPATCH_PROTOCOL.md)

Initial job **53748239** stops after **0:32** on the annotation-range event join. The collection-only amendment captures one warmed operation in each independent window and changes no inputs or comparisons. Job **53748949** finishes in **0:38**. All timings in the profile are instrumentation measurements and were excluded from comparisons. [Amendment](overlay/PROFILE_COLLECTION_AMENDMENT.md) · [Slurm status](receipts/slurm-accounting.txt)

Combine the original [E192 source](../lambada_projection_shape_audit/README.md) and this package's `overlay` in a fresh directory. The launcher authenticates both manifests. Run `python3 -B verify_public.py` to check the reported kernel families and mismatch counts from the published terminal.
