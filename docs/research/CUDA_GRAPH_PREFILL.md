# Does gate reuse carry over to CUDA graph prefill?

An earlier controlled test found less than a 1% CUDA graph speedup on the unadapted readers. The verified in-place SwiGLU change then saved about 2% of eager prefill and 17% of incremental allocation. Cross the two changes and measure how capture affects those gains and how much memory each graph retains. [Earlier graph comparison](QUERY_WINDOW_GRAPHS.md) · [Gate-buffer reuse](EVIDENCE_SYSTEM_DIAGNOSTICS.md#reusing-the-gate-buffer) · [PyTorch 2.8 CUDA graph semantics](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-graphs)

On HPG RTX PRO 6000, use one evidence-supervised adapter with the tuned protected reader or Flash. Compare separate versus reused gate storage in both static eager execution and CUDA graph replay. Precompute the full-width token positions and use the verified unpadded dispatch during capture. Warm on a side stream. Time replay with its required device input-buffer copy. Report capture time, graph-retained memory, and incremental active memory separately. Use matched batches one and four at 4K and 8K, with unpadded device-resident prompts and one batch in flight.

Before timing, require bitwise equal projected answer logits from all four modes against the ordinary eager reader on eight frozen prompts per shape and policy. Replay the first token batch again after the other inputs. Use 25 interleaved calls per mode. Report median and p95 wall and GPU latency, incremental allocation, and graph-retained allocated and reserved memory. The runtime target remains at least 2% lower median wall time for replay versus static eager at 4×8K within a fixed activation implementation. Also measure whether gate reuse retains its memory or speed gain inside capture.

## HPG results

Three of four shapes passed every required bitwise comparison and replayed input correctly after the other prompts. The 4×4K shape failed during static eager replay, before CUDA graph capture. Both gate implementations gave the same mismatch counts as each other versus ordinary eager. Flash changed one of 16 checked logits and protected changed two. The maximum absolute change was 0.125 in each reader. The 4×4K cells have no attributed timing.

The 4×8K measurements include the static input copy inside replay. Graph capture cost 144–155 ms. Times are synchronized medians over 25 interleaved calls in each cell.

| 4×8K reader | Activation storage | Static eager p50 | Graph p50 | Graph p50 reduction | Resident graph reservation |
| --- | --- | ---: | ---: | ---: | ---: |
| Protected | Separate | 1,624.42 ms | 1,623.27 ms | 0.071% | 4.47 GiB |
| Protected | Reuse | 1,590.31 ms | 1,590.22 ms | 0.006% | 3.59 GiB |
| Flash | Separate | 1,790.43 ms | 1,789.70 ms | 0.041% | 4.47 GiB |
| Flash | Reuse | 1,753.75 ms | 1,755.02 ms | −0.073% | 3.59 GiB |

All four 4×8K comparisons missed the 2% replay target. At 1×4K and 1×8K the replay gain ranged from 0.068% to 0.708%. The gate reuse improvement held inside the graph. At 4×8K it saved 1.94–2.04% elapsed time and 0.88 GiB of per-capture reservation across the readers. The measured replay allocation above its resident baseline was zero at the reported precision. Use gate reuse in the validated eager path. A separate diagnostic isolates the 4×4K path before graph capture.

[Benchmark](../../scripts/benchmark_kam_prefill_graph.py) · [Fidelity diagnostic](../../scripts/diagnose_kam_prefill_graph_fidelity.py) · [Summary and timing hashes](../../results/general_benchmarks_evidence_loss/prefill-graph-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/prefill-graph-outcomes.json.gz)

### 4×4K numerical isolation

With ordinary versus unpadded input dispatch, all sampled hidden activations and the full terminal hidden state matched bitwise in both readers. Applying the rank-two projection to the very same hidden state reproduced the original logit discrepancy exactly. Applying the ordinary rank-three projection with a single token dimension recovered all logits for both readers. The corrective repeat preserves the original dimension and the original bitwise gate. [Numerical isolation receipt](../../results/general_benchmarks_evidence_loss/prefill-graph-fidelity.json)

The corrected 4×4K repeat passed all 16 static eager logits per gate mode and 24 replay checks per reader and gate, including the input replay. With gate reuse, Flash p50 changed **823.80 → 823.05 ms** and protected **789.50 → 788.43 ms**. Incremental eager peak was **1.511 GiB** with reuse versus **1.823 GiB** for separate gate storage. These are corrected 4K timing measurements. The frozen 4×8K decision is unchanged. [Corrected 4×4K repeat](../../results/general_benchmarks_evidence_loss/prefill-graph-corrected-4x4096.json)
