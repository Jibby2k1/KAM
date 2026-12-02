# Label-blind block selection improved held ranking at fixed full rank

The maximum-logdet schedule reached **95.75%** strict cross-type pair accuracy, compared with **90.20%** averaged over four frozen uniformly sampled schedules per seed. The gain was **5.55 percentage points** with paired conditional 95% interval **[2.35, 8.63]**. All five seeds favored logdet and the registered gate passed. Complete-query accuracy rose from **64.66%** to **78.44%**, a gain of **13.78 points** [5.18, 22.69]. The independent audit reproduced the contrast as 1,279 / 23,040 more correct pair units and 529 / 3,840 complete-query units under the fixed four-schedule averaging rule.

| Schedule | Strict held cross pair accuracy | All six cross pairs correct |
| --- | ---: | ---: |
| Maximum label-blind logdet | 95.75% | 78.44% |
| Mean of four uniform schedules | 90.20% | 64.66% |
| Fixed zero offsets | 86.82% | 57.40% |

The fixed-offset comparison was descriptive. Logdet improved it by **8.92 points** on pairs [5.29, 12.19]. Within-type pair accuracy was 97.59% for logdet and 97.07% for uniform, a difference of **0.52 points** [−0.04, 1.22]. The isolated small toy used a different seed and geometry and gave −3.13 points. It carried no research gate.

All admissible schedules had exact integer design rank 144. Every fitted cell used 1,152 candidate pairs, 2,304 mirrored views and 24 candidate atoms per query and key. The four uniformly sampled controls included the optimal schedule for one seed. Its duplicate fit replay was bit-identical and remained in the average. The pre-label source had no teacher draw or validation and held outcomes. The 60-cell application took 12.69 seconds on one CPU thread. All coefficient and selection receipts were sealed before held inputs were created.

The mean summed cross-block ridge logdet was −128.13 for the selected schedule and −130.06 for uniform. The average minimum cross-block Gram eigenvalue was 0.00400 and 0.00341 respectively. The mean worst raw cross-block condition number was 18.34 and 19.77. Minimum eigenvalue and condition number did not improve on each seed. Logdet depends on feature scale as well as spread. The study supports the tested scheduling rule without isolating either source of improvement. Median warmed chooser wall time across seed brackets was about 160 µs for the two-direction exact-grid logdet choice and 8.3 µs for drawing the four uniform schedules. Those CPU clocks exclude source construction, diagnostics, fitting and inference.

Intervals pair fresh codebook seeds, query groups and both fixed teacher gauges. They condition on the four preregistered uniform draws and reused key codebooks. Each exposure comparison uses the same rank-three learner and fixed training count. These generated data provide no native retrieval or deployment latency estimate.

## Immutable receipts

- Protocol `7d7ac4cd8f133adc0b27a371402cb0346be9e15330e3c8ed7927a48f17ad94ed`.
- Pre-label source `1cd66bb45d9aed2cc1aeed154ee34d87958d840b09b93c9be1e1fdbbbaad300f`.
- Selection timing `01d7202f49b8c45edd77c3f0b0582a6afd9c202b772dee775331efcb65a0e071`.
- Before-held 60-cell fit seal `5c0b6d700295ff084112b4b95f63521fd6e89cae4fafecf60a49a22240e5d4d1`.
- Full aggregate `a87d1acb738fefa7150d202b34a01fcce111ac331364af28ed6613e52dc1f6e0`.
- Independent audit `c1c7c40efb2467571de4d399b8b863366f8d47977235cad65d915e1566e9a89d`.
- Toy aggregate `6d889947f3fe0ec74a7ff001f55c0c618a7ad9d23f3428530ac1c07ae8259579`.
