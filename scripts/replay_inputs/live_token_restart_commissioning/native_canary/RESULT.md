# Exact restart restoration reproduces the forward loss and diverges by clipping

Restoring all six training states twice reproduces the initial weights and AdamW moments exactly. The two replicas then use the same invented batch and archived computation. Cross-entropy, KL, and combined loss are bit-for-bit equal in **all six** pairs. The gradient norm used for clipping differs in **all six** pairs. Exact replay fails its strict gate. [CPU state admission](../RESULT.md) · [Component-level aggregate](restart-diagnostic.safe.json)

| State comparison | Pairs or tensors with different words | Largest absolute difference |
| --- | ---: | ---: |
| Cross-entropy, KL and combined loss | 0/6 each | 0 |
| Gradient clipping norm | 6/6 | 0.000236 |
| Updated adapter tensors | 144/144 | 4.41 × 10⁻⁸ |
| First AdamW moment | 144/144 | 1.35 × 10⁻⁵ |
| Second AdamW moment | 144/144 | 7.26 × 10⁻⁹ |
| AdamW step counter | 0/144 | 0 |

The first attempt **54148167** stops at a single combined exactness check. The follow-up **54149096** completes in **35 seconds** and reports every category for all six restored states. Each pair uses different CPU and CUDA default RNG states, and the tested update consumes neither default stream. Its equal scalar losses identify agreement at those forward measurements. Its earliest observed difference is the clipping norm, which is computed before AdamW. A pre-clipping comparison can distinguish input gradients from the norm reduction. Backend flags identify allowable kernels. Attribution to an executed kernel needs a separate trace. [Initial check](verify_native_restart_canary.py) · [Follow-up](diagnose_native_restart_canary.py) · [PyTorch 2.8 reproducibility](https://docs.pytorch.org/docs/2.8/notes/randomness.html)

Both jobs used the same fixed **8 by 513 invented token batch** and the originally serialized terminal learning rate on the RTX Pro 6000 runtime. The 12 diagnostic updates remained in memory. The aggregate contains exactness counts and maximum differences, with SHA-256 **60df0a044e626ac85aa50561d70a2d6995e66769a6ca246c66189c0c44c1cd72**. [Original exact batch](restart_canary.sbatch) · [Diagnostic batch](restart_diagnostic_v2.sbatch)

## Deterministic execution resolves the tested one-step mismatch

GPU job **54149715** ran the original and strict deterministic conditions in two fresh processes on the same RTX Pro 6000. In the original condition, **108 of 144** parameter-gradient tensors already differ before clipping. The maximum absolute pre-clipping discrepancy is **0.00048828125**. All six exact-update pairs therefore fail. In the deterministic condition, **all 144** pre-clipping gradients match bit for bit and **all six** full-update pairs pass, including clipping, updated weights and both AdamW moments. First-replica cross-entropy, KL and combined loss match bitwise between the two conditions at all six states. [Original-policy trace](trace-default.safe.json) · [Deterministic trace](trace-deterministic.safe.json)

The deterministic process enables PyTorch's strict deterministic algorithms, sets cuDNN deterministic mode with benchmarking disabled, and launches with the cuBLAS workspace configuration before importing the runtime. The result certifies the combined configuration on this invented batch. An individual kernel attribution needs a separate dispatch trace. A longer continuation needs a frozen content-audited exposure plan and its own controls at later steps. [PyTorch strict deterministic operations](https://docs.pytorch.org/docs/2.8/generated/torch.use_deterministic_algorithms.html) · [cuBLAS workspace and reproducibility](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility)

The one-GPU job completed in **60 seconds**, including both independent model loads. The exact safe SHA-256 values are **d97d4588f958e01caf8ec47cb9cd1764a7e29b2d8a8b46788fbd6bcab203139e** and **293211c11b434a4d1681ba3d9219fd32aff0ae18c6a597f3d1cb7eabd7fb7f34**, respectively. [Two-process runtime](restart_trace_v3.sbatch) · [Gradient comparisons](trace_native_restart_canary.py) · [Generated fixtures](fixture_trace_native_restart_canary.py)
