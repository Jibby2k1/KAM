# E373 · BF16 choice-projection reduction mode

Disabling PyTorch's BF16 reduced-precision reduction flag removed more than 99.6% of the restricted projections’ bit mismatches on both GPUs. The full-vocabulary reference stayed bitwise identical through True → False → restored True. Each restriction still differed from untouched full-On in five of 6,318 generated candidate logits on each GPU, so both missed the registered exact-bit gate.

| GPU | Candidate projection | BF16 bit mismatches, On → Off | Canonical winner changes with On, original/reversed option order | Top tie presence / top set changes with On |
| --- | --- | ---: | ---: | ---: |
| L4 | Compact 2/3/4 rows | 1,771 → 5 | 23 / 23 | 26 / 36 |
| L4 | Zero-padded 128 rows | 1,555 → 5 | 16 / 15 | 31 / 31 |
| RTX PRO 6000 | Compact 2/3/4 rows | 1,771 → 5 | 23 / 23 | 26 / 36 |
| RTX PRO 6000 | Zero-padded 128 rows | 1,495 → 5 | 9 / 12 | 21 / 21 |

Every figure compares with the untouched full-On projection. Each display order has 2,106 candidate-row decisions, and the tie-presence and top-set counts are invariant to the displayed permutation. With Off, all four restricted device/path combinations had zero winner, top-tie-presence, and top-set differences in either order. Compact Off and padded Off also agreed bit-for-bit within each GPU. All residual mismatches were numerical. The largest absolute difference was 0.0078125.

Both GPUs reproduced all 156 original E355 count-signature cells and all within-mode and restored-On checks. The residual count was two in the original generated panel and three in the fresh panel. The same case strata remained on both GPUs: original B1, random scale 0.125 with K3/K4, and fresh B16, random scale 1 with K2/K3/K4. The five counts include repeated projections of two generated input tensors across candidate widths. The verified receipts identify strata and mismatch counts. Historical raw logits and exact cross-device residual positions were outside the receipt.

The flag controls applicable mixed-precision reductions and may also affect GEMM algorithm selection. This experiment identifies its effect on the generated panel under PyTorch 2.8.0+cu128. Operator latency, native benchmark quality, and serving equivalence remain outside the experiment. [PyTorch 2.8.0 CUDA BLAS source](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/cuda/CUDABlas.cpp#L1134-L1167), [cuBLAS 12.8.1 math modes](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasmath-t)

Slurm completed both jobs with exit 0:0 and one GPU each under the Joel account. Job 53820768 ran 21 seconds on the L4, and 53820770 ran 9 seconds on the RTX PRO 6000. These are whole-job times. The independent verifier authenticated both aggregate hashes and recomputed all 312 per-device case contrasts, both panel totals and the pooled totals from the safe count rows.
