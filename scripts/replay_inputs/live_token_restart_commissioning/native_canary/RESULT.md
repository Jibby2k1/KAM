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
