# Source-span evidence transport replicates on fresh Natural Questions articles

On **96 Natural Questions articles**, the annotated witness span carries **+0.790 [0.595, 0.986]** teacher-forced nats per answer token after block 16 in the focal SiLU-256 state. Its advantage over the equal-width editorial span is **+0.806 [0.611, 1.002]**. Both intervals are simultaneous 95% intervals from the registered four-effect family. The witness and witness-specific effects are positive in every fixed fit. All focal stock and replication gates pass. [Frozen comparison](PROTOCOL.md) · [Safe aggregate](fresh-source-span.safe.json)

| Query map and age | Witness transport | Editorial transport | Witness minus editorial |
| --- | ---: | ---: | ---: |
| Linear, 64 | +0.773 [0.599, 0.984] | −0.019 [−0.032, −0.007] | +0.792 [0.614, 1.006] |
| SiLU, 64 | +0.772 [0.599, 0.983] | −0.020 [−0.033, −0.008] | +0.792 [0.615, 1.005] |
| Linear, 256 | +0.791 [0.615, 1.001] | −0.014 [−0.027, −0.002] | +0.805 [0.626, 1.016] |
| SiLU, 256 | +0.790 [0.614, 1.001] | −0.016 [−0.029, −0.004] | +0.806 [0.626, 1.018] |

Table intervals are pointwise. In the focal state, witness acquisition is **+0.669 [0.502, 0.872]** and witness removal is **+0.912 [0.707, 1.147]** on their oriented scales. Stock sham-minus-removed is **+1.485 [1.228, 1.755]**. The result identifies a source-specific causal difference at this cut for the frozen reader and offered answer tokens. [Development result](../nq_source_span_transport/RESULT.md)

[Figure](../../../docs/demo/media/nq-fresh-source-span.png) · [Vector PDF](../../../docs/demo/media/nq-fresh-source-span.pdf) · [Plot source](plot_nq_fresh_span.py)

## What the architecture contrasts resolve

The late specificity difference for SiLU minus linear is **+0.000989 [−0.194405, +0.196383]** simultaneous. The corresponding query-map difference in learning from update 64 to 256 is **+0.000754 [−0.194640, +0.196149]**. Both have two positive fixed fits out of three. The prespecified unstudentized maximum-deviation family assigns the same **0.195394** radius to the two large focal effects and both architecture contrasts. Their descriptive pointwise intervals are **[−0.002230, +0.004195]** and **[−0.003306, +0.004835]**. The simultaneous decision stays **inconclusive** for both architecture contrasts. Their registered intervals contain zero and the **+0.05** gain, and extend beyond the practical equivalence band. The focal pass and two missed architecture gates authorize the separately frozen source-component and untouched-pretrained controls on this same role. [Component comparison](../nq_source_span_component/PROSPECT.md) · [Pretrained comparator](../nq_base_source_span/PROSPECT.md)

## Exact roles and computation

Publisher-training articles are drawn from the first successful 24-member prefix after screening against known older roles. The sealed confirmation and engineering sets allocate 48/48 and 8/8 articles across 2K–4K and 4K–8K widths. The 96 scored articles each contribute two query maps and two updates for all three fixed fits. The 20,000 whole-article bootstrap draws preserve those crossed cells and width strata. Independence covers the matched historical keys and source roles. Bodies were recovered for 592 of the 880 named Natural Questions article IDs. Older bodies from the remaining 288 and pretraining exposure leave residual overlap scope. [Original source capacity and known history](EXECUTION.md)

The original source-seal CPU job **54151946** succeeded. CPU jobs **54160040** and **54160041** materialized disjoint roles. Engineering GPU arrays **54160820/54160821** and owner gate **54161968** verified all 192 article-by-state replays. Confirmation arrays **54162375/54162376** ran 1,152 article-by-state replays. The full embedding-union tests reproduce opposite-host likelihood words on all **2,304** confirmation checks and **384** engineering checks. All GPU jobs used RTX PRO 6000s from UF-DSI or Joel Harley and zero Bala GPUs. CPU grade **54165225** completed in **12 seconds** with output SHA-256 `fe7f10c8e99c2923239b21c9b30ac47a8f9bd8002950315bbd3a820309bad2fd`.
