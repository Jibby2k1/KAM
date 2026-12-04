# Removing the shared answer bias recovers target-only signal

All 448 raw Llama presentations favored A. An answer-blind shared offset trained on the filler margins recovers **14/56** diagnostic queries in both answer orders with target-only evidence and **8/56** with the full packets. Centering each query’s two raw margins recovers **42/56** target-only queries and **28/56** full-evidence queries. Centering requires both option orders. It still leaves the full-evidence context count at **0/14**. [Frozen diagnostic](FORMAT_DIAGNOSTIC.md) · [Verified aggregate](noaa-reader-format.safe.json)

| Control and diagnostic | Correct presentations | Both orders correct | Strict contexts |
| --- | ---: | ---: | ---: |
| Target-only, original | 56/112 | 0/56 | 0/14 |
| Target-only, filler median | 70/112 | 14/56 | 0/14 |
| Target-only, centered mirrors | 84/112 | 42/56 | 4/14 |
| Full evidence, original | 56/112 | 0/56 | 0/14 |
| Full evidence, filler median | 53/112 | 8/56 | 0/14 |
| Full evidence, centered mirrors | 56/112 | 28/56 | 0/14 |

The frozen filler median B-minus-A offsets were **−10.9375** with target-only evidence and **−13.25** with the full packets. For a diagnostic query with raw margins $b_0,b_1$, mirror centering produces $(b_0-b_1)/2$ and its negative. The common part cancels exactly. In the target-only carrier, the difference follows the category on 75% of diagnostic queries. With multiple candidate scopes, that contrast has 50% both-order correctness. The two-pass repair gives a stronger readout test against a shared letter preference. Each result remains on the same reused western development panel. [Original raw competence result](READER_DEVELOPMENT_RESULTS.md)

The typed solver gets all 112 scopes and endpoints exactly. The frozen reader diagnosis motivates one prespecified transport factorial crossing ordinary decimal amounts and literal Yes/No tokens. The original reader competence decision stays stopped. [Transport prospect](READER_TRANSPORT_PROSPECT.md)

CPU job `54077340` ran on HPG using the existing, sealed worker margins. The independent source remains unopened. [Diagnostic implementation](diagnose_reader_format.py)
