# Matched Q/K activation transfer on FewRel

FewRel provides natural Wikipedia sentences and human-reviewed directed relations. Use only the pinned author training member with a separately locked alias and span geometry. Pair sentences with the same property and opposite order of the directed endpoints. The materialization uses **1,142 primary matched pairs** across creation, institution, and place, and **311** secondary pairs from the single-property kinship panel. All **2,906** source sentences have distinct exact fingerprints and **5,812** distinct entity IDs. The source lacks article identifiers. It leaves article-level, near-duplicate, and pretraining independence unresolved. [Author benchmark](https://aclanthology.org/D18-1514/) · [Source qualification](../fewrel_role_source/README.md)

## Fit and score

Each fold fits on one family, selects on another and scores the third. Five paired initializations, identical exposures, two rates and three checkpoint ages give **360** checkpoints and **60** selections. Only the current fold's separate fit and development label files are read during fitting. The runner checks all three selection receipts and checkpoint hashes before opening the held-out scoring phase. A second independent materialization reproduced all 18 inputs byte for byte. A second independent end-to-end fit reproduced feature identities, 360 checkpoint identities and all numerical outcomes. [Split commitments](source-split-commitments.json) · [Independent fit receipt](independent-fit-receipt.json)

All heads have **26,353** parameters and identical input features. Those features come from a relation descriptor and local hashed context around each endpoint, with both candidate surface names masked in the primary task. For either composition, a shared typed executor negates the raw two-candidate score gap for the complementary role. Strict pair correctness requires both natural sentences to be correct for both requested roles and candidate layouts. The executor gives exact logical role complement by construction. It leaves semantic grounding to the fitted orientation scorer. [Locked fit and decision criteria](protocol.json) · [Checked paired-role algebra](../fewrel_paired_role_invariance/README.md)

| Head activation | Exact held-out pairs | Individual view accuracy | Binary NLL, nats |
| --- | ---: | ---: | ---: |
| Affine | 41.59% | 64.62% | 1.57954 |
| SiLU query | 40.10% | 63.77% | 1.32916 |
| SiLU key | 41.81% | 64.62% | 1.58383 |
| SiLU query and key | 40.15% | 63.85% | 1.29202 |

Macro means give equal weight to each held-out family and fit seed. On exact pairs the registered SiLU-both minus affine comparison is **−1.44 percentage points [−2.66, −0.16]**, conditional on the three families and five fitted seeds. One seed improves and all three family averages decline. The five-point advancement gate fails. Creation is the strongest affine family at **65.59%** and place is at **24.28%**, close to the independent fair-orientation reference of 25%. Fixed earlier/later-subject policies score exactly 0% on strict pairs. The literal-name and isolated kinship checks retain the same selected weights. [Aggregate metrics for each family and seed](../../../results/general_benchmarks_evidence_loss/ld05-fewrel-role-transfer.json)

## Confidence diagnostic

After the primary results, fit one positive logit scale per selected checkpoint using only its separate development family. Applying it to the already scored panel preserves every rank sign. Affine log loss moves from **1.57954 to 0.64963**, and both-SiLU from **1.29202 to 0.65686**. Calibrated Brier scores are **0.22488** and **0.22811**. Source-orientation AUROC is **0.69921** and **0.69468**. The raw log-loss ordering reverses after temperature tuning. This same-panel diagnostic separates confidence from the registered ranking result. [Calibration protocol](calibration-protocol.json) · [Calibration metrics](../../../results/general_benchmarks_evidence_loss/ld05-fewrel-role-transfer-calibration.json)

## Reproduce

All text, labels, IDs, examples and weights remain in local scratch. Obtain source files through the [source package](../fewrel_role_source/README.md). Use the [materializer protocol](materialize/protocol.json) and the command below to build the reader split in scratch. Then run the local fixture, blind feature phase and disjoint fits in Python 3.11 with PyTorch and NumPy.

~~~sh
python3.11 -B materialize/materialize.py --source "$FEWREL_SOURCE_REPLAY" --work "$READER_SPLITS"
python3.11 -B run.py fixture
python3.11 -B run.py encode --source "$READER_SPLITS" --work "$WORK"
python3.11 -B run.py fit --source "$READER_SPLITS" --work "$WORK" --threads 1 --workers 3
python3.11 -B run.py test --source "$READER_SPLITS" --work "$WORK"
python3.11 -B verify_public.py
~~~

For the retrospective scaling diagnostic on a fresh fit, run `diagnose_calibration.py` with the same source and work paths, a new output path, and `--expected-seal-sha256` set to the independently generated selection seal's hash.

The CPU policy was chosen for this small head. The generated step medians were **0.438, 0.435 and 0.480 ms** at one, two and four threads using this local PyTorch build. Each actual fold ran on one CPU worker in parallel with the others. The historical seal identifies the model and devices used for the archived results. [Device fixture](generated-device-check.json) · [Archived validation grids](../../../results/general_benchmarks_evidence_loss/ld05-fewrel-role-transfer-selection.json.gz)

## Where the held-out relation features lie

The training query spans have ranks **2, 2 and 5** in 97 dimensions. Depending on the family, **43.38–63.31%** of held-out relation-feature energy lies outside the fitting span. About **31.5–31.8%** of the fitted first-layer update energy lies in that complement across the activation arms, relative to decayed initialization. Restricting the input to the fit span gives strict paired accuracy **39.19% affine and 41.66% both-SiLU**. Keeping only the shared constant gives **43.15% and 43.62%**. These are frozen-weight interventions on the already scored panel. They show descriptor sensitivity under this feature map, with no independent advance or generalization claim.

Lean proves that an unrestricted linear first layer is identified exactly on the training query span. Off the span, a rank-one perturbation can preserve every training activation while moving the held-out first-layer activation by an arbitrary vector. The norm bound uses the size of the uncovered component. The proof treats a positive diagonal preconditioner separately from the actual optimizer trajectory. [Retrospective protocol](query-span-protocol.json) · [All intervention metrics](../../../results/general_benchmarks_evidence_loss/ld05-fewrel-query-span.json) · [Lean proof](../query_span_identifiability/README.md)

To replay the diagnostic, run the Python query-span script with the same source and work paths, a new output path, and the corresponding selection seal hash if replaying independent timings. The checker verifies that restoring the complement preserves training first-layer activations to 1e-6.
