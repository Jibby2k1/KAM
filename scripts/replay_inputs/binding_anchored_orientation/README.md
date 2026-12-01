# Bind with a different cue direction in each evidence family

Each generated group has its own unit directions $A,B$ and orthogonal nuisance centers. The query includes $uA$, and candidate $a$ includes $avB$. Visible anchors carry independent orientations $s_q A$ and $s_k B$. The correct candidate is $a=uvs_qs_k$. The four worlds keep the raw query and candidate features identical and vary the two visible anchor signs. For any raw view, two worlds prefer each candidate. Without the anchor inputs, any deterministic ranker achieves at most half the marginal decisions and cannot solve the full group. [Frozen family and counterfactual design](protocol.json)

A candidate score formed by multiplying the two local dot products gives
$(\langle q,s_q A\rangle)(\langle k_a,s_k B\rangle)=auvs_qs_k$.
No information from another view enters this score. The scalar products are unchanged if the raw vector and its anchor undergo the same orthogonal coordinate change, even when each side uses a different orthogonal map.

Use six paired seeds, **3,282** parameters per head, and 36 CPU fits. Compare masked anchors, concatenated raw anchors, and the same raw input plus the one local dot product on each side. Fit raw-affine and SiLU Q/K readers at all treatments. Fit and development use the first eight coordinates. Two independent test panels contain **192** new families per seed. In the first, the families use the same eight-dimensional coordinate support. In the second, the entire cue and nuisance support moves into the orthogonal eight coordinates. A strict family success requires all four views in all four orientation worlds. [Full selection and held-out outcomes](../../../results/general_benchmarks_evidence_loss/ld-generated-binding-local-orientation.json.gz)

| Observation and reader | Familiar coordinate support, of 1,152 | Orthogonal unseen support, of 1,152 |
| --- | ---: | ---: |
| Raw features with anchors masked, affine | 0 | 0 |
| Raw features with anchors masked, SiLU Q/K | 0 | 0 |
| Concatenated raw anchors, affine | 0 | 0 |
| Concatenated raw anchors, SiLU Q/K | 1,152 | 0 |
| Concatenation plus dot features, affine | 1,152 | 1,152 |
| Concatenation plus dot features, SiLU Q/K | 1,152 | 1,152 |

The registered affine anchor-product gate passes in both panels. Reversing the observed query anchor at each fixed product-input checkpoint changes its score decisively: both heads now give zero correct individual decisions in both panels. This is a deliberately separated support shift with valid anchors supplied by construction. It tests acquiring and using a geometry. A practical text system still needs an independently justified, inference-visible anchor construction.

~~~sh
python3.11 -B scripts/replay_inputs/binding_anchored_orientation/verify_public.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3.11 -B \
  scripts/replay_inputs/binding_anchored_orientation/run.py "$OUTPUT" "$SELECTION" \
  scripts/replay_inputs/binding_query_key_placement/run.py
~~~

The original used local CPU with one Torch thread, NumPy 2.4.6, and PyTorch 2.10. A second replay gives identical selected checkpoint hashes and every numerical result excluding measured times. The lock records a correction to a summary field name from mean to median NLL without changing its value.
