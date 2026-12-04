# Pretrained Llama is sufficient for the tested witness transport

Untouched Llama carries **+0.829 [0.624, 1.033]** nats per answer token through the annotated witness positions after block 16. The witness exceeds the equal-width editorial control by **+0.845 [0.641, 1.050]**. Both are simultaneous 95% intervals. The pretrained reader clears the registered stock, witness and specificity gates across the original 96 articles. [Frozen base comparison](PROSPECT.md) · [Exact aggregate](base-source-span.safe.json) · [Course figure](https://www.raulv.dev/KAM/results.html#nq-base-source-span) · [Figure renderer](plot_base_span.py)

| Comparison | Witness transport, nats/token | Witness minus editorial, nats/token |
| --- | ---: | ---: |
| Untouched Llama | +0.829 [+0.624, +1.033] | +0.845 [+0.641, +1.050] |
| Linear adapter at 256 minus untouched Llama | −0.038 [−0.242, +0.166] | −0.040 [−0.244, +0.164] |
| SiLU adapter at 256 minus untouched Llama | −0.038 [−0.243, +0.166] | −0.039 [−0.243, +0.165] |

The two fitted differences are negative on every fixed fit and have registered intervals spanning zero, both edges of the ±0.05 equivalence band, and the +0.05 gain target. Increment, attenuation and practical equivalence all remain unresolved. The fitted-minus-base comparisons use one base measurement per article paired with each of the three fitted repeats. Simultaneous intervals use the registered six-effect maximum-deviation bootstrap with 20,000 width-stratified whole-article draws. [Original matched-adapter replication](../nq_source_span_confirm/RESULT.md)

The untouched stock response to evidence removal is **+1.577 [1.291, 1.875]** pointwise. Its witness transport is **+1.012** on the 48 2K–4K articles and **+0.646** on the 48 4K–8K articles. The corresponding specificity values are **+1.042** and **+0.649**. These group means describe the width bands of the original source role, whose content also differs. The target throughout is the likelihood of the same offered answer tokens.

The original focal replication and two missed architecture gates activated this secondary comparison. The pretrained model has all live-token adapters absent. The six prior late fitted states use their original tapes on the same articles and are paired without rerunning the fitted models. The grade authenticates the source geometry, opaque case order, full tape set and exact embedding-union likelihood replay before calculating aggregate effects. GPU jobs **54165383** and **54166240** ran on Joel Harley’s non-Bala allocation in **1m28s** and **6m12s**. CPU grade **54171238** finished in **8 seconds**. The released aggregate SHA-256 is `f378a351c981881dcff11c3ad484778917ba7f2e0bd46e35afa6db5ddc83d6ec`. [Execution and role checks](EXECUTION.md)
