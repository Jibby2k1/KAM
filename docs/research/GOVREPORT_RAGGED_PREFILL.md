# Locate the numerical difference in unrestricted prefill reuse

Reusing an aligned 4K prefix inside an 8K input was exact in the three-arm layer trace. The earlier unrestricted reuse produced token-loss differences as high as 0.66 nats. Revisit six original throughput reports selected by their largest recorded errors. Recompute every distinct-shorter-width request under both its own prefill and the longest call from the same origin. Score the original target tokens with the original projection slices. This is a failure analysis on previously observed reports. [Aligned controls](GOVREPORT_PREFILL_NUMERICS.md#aligned-shape-results-across-all-three-arms) · [Original numerical errors](SHARED_PERPLEXITY_PREFIX.md#measured-speed-and-token-level-differences)

For the worst recomputed target per report and checkpoint, trace the hidden state at its predecessor. Record the first sampled module that differs, using the normalized layer input, Q/K/V outputs, the attention output before and after its projection, and the layer output. Also run the longer prefill with its shape rounded up to a multiple of 256 by inserting padding tokens to the right. In exact causal arithmetic, these future tokens cannot affect the target state. Compare the rounded input with each original shape and preserve the result for all width pairs. The trace can identify a numerical stage under these concrete inputs. It leaves adoption to the separate fidelity benchmark.

## Where the worst token first changes

All 18 selected checkpoint-and-document cases reproduced their previous maximum error exactly. Each arm tested **34** paired windows and showed exactly **12** changed pairs. Every change started with a **2,048-token** reference. Eight per arm used an already aligned 8,192-token merged window, two used width 7,738, and two used width 7,977. All other sampled pairs agreed.

| Arm | Worst reproduced token NLL difference | First changed measured site in selected cases |
|---|---:|---|
| Untouched Llama | 0.54549 | Layer-zero output |
| Live soft | 0.51167 | Layer-zero output |
| Live top four | 0.66026 | Layer-zero output |

For the ten pairs per arm whose longer width rounded up to a multiple of 256, EOS padding changed **none** of the error maxima. At the worst target in every checkpoint-and-document case, layer-zero input normalization, Q/K/V projections, the attention output and its output projection matched exactly. The first changed monitored site was the complete layer output. The next probe can inspect post-attention normalization, the gated MLP and the residual addition separately. The retrospective panel was deliberately selected for large errors. [Signed numerical trace](../../results/general_benchmarks_evidence_loss/govreport-ragged-prefill-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/govreport-ragged-prefill-scheduling.txt)
