# The incoming residual carries the measured witness effect

On 96 previously confirmed Natural Questions articles, the incoming residual at the annotated witness rows carries **+0.791 [0.597, 0.986]** nats per answer token after block 16. Its witness-minus-editorial specificity is **+0.807 [0.613, 1.001]**. The adapter write at this boundary averages close to zero. The residual passes both registered transport gates and the residual-over-adapter specificity gate. [Frozen comparison](PROSPECT.md) · [Exact aggregate](crossed-source-components.safe.json) · [Course figure](https://www.raulv.dev/KAM/results.html#nq-crossed-source-components) · [Figure renderer](plot_nq_xu.py)

| Signed metric, nats per answer token | Mean | Simultaneous 95% interval |
| --- | ---: | ---: |
| Incoming residual witness transport | +0.79126 | [+0.59684, +0.98568] |
| Incoming residual witness minus editorial | +0.80694 | [+0.61252, +1.00136] |
| Local adapter witness transport | −0.00086 | [−0.19528, +0.19356] |
| Local adapter witness minus editorial | −0.00072 | [−0.19514, +0.19370] |
| Adapter minus residual specificity | −0.80766 | [−1.00208, −0.61323] |

The residual witness effect is positive in all three SiLU fits at update 256 and in both context bands. It is **+0.968** for 2K–4K and **+0.615** for 4K–8K. These are descriptive means from two groups whose content and context length differ. The witness effect in the original full swap averaged **+0.669** when acquired and **+0.912** when removed. At each host, the residual allocation carries both edges, and the measured interaction with the local adapter in the witness bank is **+0.00068** on the witness-removed host and **+0.00133** on the editorial-sham host. The interaction and width means are descriptive. Both registered adapter intervals extend beyond the **±0.05** practical equivalence band. [Original full-span confirmation](../nq_source_span_confirm/RESULT.md)

## Which mechanism did the transplant measure?

In each host, the original adapter runs before the output patch. At the selected source rows, cross the frozen incoming residual X and local adapter output U captured from the two original worlds. Use the model's exact cast and addition to produce the patched outgoing residual. Average the two signed edges for each component at the two possible states of the other component, then average the two original hosts. The two allocations add to the original full-bank transport. This allocates any local interaction equally by definition. Gold answer token identities and every other row stay fixed.

The median native per-row displacement across 288 article–fit cells was **10.430 RMS L2** for X and **0.459** for U at the witness. The editorial values were **10.434** and **0.467**. This is dominance at the observed native amplitudes. Sensitivity to equal-norm changes and the separate contributions of upstream paths remain open. Earlier adapter writes can already flow into X. The untouched Llama test separately shows that the pretrained backbone alone can carry a witness effect on these articles. [Untouched-Llama control](../nq_base_source_span/RESULT.md)

The same 96 article groups and position order come from the earlier confirmation. The three checkpoint fits are fixed repeats. Simultaneous intervals resample whole articles inside the two width bands using the preregistered common maximum-deviation band. Everything reports teacher-forced likelihood of the offered answer tokens. The focal branch was selected because the source effect replicated and neither SiLU gain comparison passed. This follow-up estimates a local component contrast in the three focal SiLU checkpoints. The original matched architecture comparison remains the authority for the linear and SiLU differences.

The repaired engineering array **54171869** and CPU gate **54172697** passed all 48 engineering article–fit cells. The three held jobs **54172955_3**, **54172955_7** and **54172955_11** ran on Joel Harley’s non-Bala allocation in **10m31s**, **10m31s** and **10m32s**. CPU grade **54174704** completed in **9 seconds**. The aggregate verifies the archived full-bank score and geometry, the original passive and patched identity controls, and exact input custody before computing results. The earlier engineering launch stopped at checkpoint admission before any case edit. The replacement preserved separate checks on the archive file and the loaded tensors. The published aggregate SHA-256 is df861528b8b3947a9b558e1244d24a01bd9a3b9578d9e044a8a4e80cf986c98a. [Execution contract](EXECUTION.md)

The figure renderer verifies the aggregate digest. The PNG reproduced byte-for-byte in two Python environments. The vector PDF embeds environment-specific font subsets and rendered pixel-identically in both replays. [Figure renderer](plot_nq_xu.py)
