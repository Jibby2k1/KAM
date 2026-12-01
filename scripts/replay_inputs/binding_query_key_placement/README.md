# Put the same binding cues on different sides of the attention score

The label selects candidate $a=uv$ for each of the four combinations of $u,v\in\{-1,1\}$. Change only which input carries the two factors. Use $z_q,z_k$ for nuisance components shared across each group's four views, with paired clean and doubled nuisance strength. The signal directions are orthonormal within each side, freshly drawn per seed and fixed across the fitted and held-out groups in that seed. The experiment uses generated features. [Placement design and frozen thresholds](protocol.json)

| Placement | Query representation | Key for candidate $a$ |
| --- | --- | --- |
| Query side | $z_q+ux+vy$ | $z_k+aw$ |
| Split across sides | $z_q+ux$ | $z_k+avw$ |
| Key side | $z_q$ | $z_k+uz+avw$ |

A raw affine dot score is already bilinear across query and key. The split placement exposes the product directly as a matching score, with $a\,u\,v$ positive for the correct candidate. In the query-side placement, the two candidate vectors stay fixed in all four views, making the score margin affine in $(u,v)$. In the key-side placement the shared $u$ term cancels from the raw affine candidate difference. A nonlinear map can bind factors on the side that holds both. The two fixed-key affine ceiling remains the one already proved in the [evidence-binding study](../../../docs/research/NONLINEAR_QK_EVIDENCE_BINDING.md).

The **144** CPU fits use six paired seeds, **2,008** trainable parameters per head, identical zero-residual initial predictions and the same optimizer exposure. Each arm selects from five ages on 96 disjoint development quartets before the held-out generators run. Every seed contributes 256 fresh quartets at each nuisance strength. Both levels give the same strict decisions below. The full archive includes marginal outcomes, negative log loss, candidate reversal checks and per-seed counts. [Locked fit and test scores](../../../results/general_benchmarks_evidence_loss/ld-generated-binding-query-key-placement.json.gz)

| Head and score | Query side, of 1,536 | Split, of 1,536 | Key side, of 1,536 |
| --- | ---: | ---: | ---: |
| Affine raw dot | 0 | 1,536 | 0 |
| SiLU query, raw dot | 1,536 | 1,536 | 0 |
| SiLU key, raw dot | 0 | 1,536 | 1,536 |
| SiLU on both, raw dot | 1,536 | 1,536 | 1,536 |
| Affine cosine | 0 | 1,536 | 1,536 |

## Isolate the affine cosine key-side result

A raw affine key map can construct $k_a=(1,u-av)$. With fixed query $(1,0)$, cosine assigns $1/\sqrt{1+(u-av)^2}$, so the correct candidate scores **1** and the other scores $1/\sqrt{5}$. The new diagnostic holds the six originally selected cosine affine checkpoints fixed and opens two additional nuisance blocks totaling **3,072** quartets. [Follow-up protocol](normalization-protocol.json)

Native cosine and key-only normalization each solve **3,072/3,072**. Raw dot, query-only normalization, a shared key denominator, exchanged candidate denominators, and ranking only by key norms each solve **0/3,072**. Candidate-specific key normalization is necessary for these fitted readers. The separate norm-only failure shows that their learned numerator and normalizer work together. The explicit ideal construction uses a constant numerator and provides a separate capacity witness. [Fresh paired intervention and exact decomposition](../../../results/general_benchmarks_evidence_loss/ld-generated-binding-key-normalization.json)

This study gives exact input-geometry conditions and a generated acquisition comparison. In the prior natural-encoder experiments, every learned head remained below **0.2%** strict binding on the two size-qualified panels. Learning representations that expose the required features remains a separate question. [Frozen-encoder results](../../../docs/research/NONLINEAR_QK_EVIDENCE_BINDING.md#five-seed-hipergator-results)

## Replay

The original CPU exercises used Python 3.11, NumPy 2.4.6, PyTorch 2.10, float64 and one Torch thread. Checkpoint state digests, selected ages and all numerical test metrics replay exactly on the original platform. The training-time field varies. The follow-up receipt reproduces byte for byte across two hash seeds.

~~~sh
python3.11 -B scripts/replay_inputs/binding_query_key_placement/verify_public.py
python3.11 -B scripts/replay_inputs/binding_query_key_placement/run.py "$OUTPUT" "$SELECTION"
python3.11 -B scripts/replay_inputs/binding_query_key_placement/normalize.py "$FOLLOWUP_OUTPUT" "$SELECTION"
~~~
