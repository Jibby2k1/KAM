# Can a dedicated state carry the cue that breaks a lexical tie?

A learned signed-product state carries a controlled selection cue across longer gaps and delays than it saw in training. It clears the prespecified mechanism gate in all three seeds. Its average lead over a parameter-matched additive scan under both shifts is 5.08 percentage points. One seed ties, so the stricter architecture superiority rule does not pass.

## Equal lexical evidence in all four worlds

Start with a suffix and candidate tokens drawn from tied classes in previously opened text. Supply two marker-to-token records. The selector chooses one marker and an independently assigned distractor supplies a competing marker. Compensating old positions keep the full token multiset fixed. The same final 96 tokens, candidate inventory, and causal suffix-depth count histograms occur in all four worlds. A count-only chooser therefore sees identical evidence while the selected candidate changes. The marker-to-token map is provided to the final readout. The experiment trains cue transport, with record interpretation held fixed.

The models see a separate state stream containing the cue and distractor roles, with filler drawn from the original text. The fitting set contains 1,024 families. The 128 held families have separate source hosts and four worlds apiece. All models train with a 1–6 token role-to-marker gap and a 100–125 token retention delay during fitting. Held shifts use 16–24 and 178–220, respectively. The cue roles and compensating edits are constructed. This is a controlled associative-recall diagnostic inspired by the distinction between carrying an association and storing its surrounding text. [Induction heads](https://arxiv.org/abs/2209.11895) · [Associative recall and model comparisons](https://arxiv.org/abs/2312.04927)

## What was matched

The GRU, tied two-pass causal dot-attention encoder, additive scan, and signed-product scan all use 73,600 active parameters. Paired seeds use the same 640 updates, 40,960 supervised worlds, and identical token counts and world order. These parameter and exposure controls do not imply equal operations or latency.

The two scans use the same input-dependent diagonal recurrence and an identical readout. The first stage carries role information. The second updates its state using an additive or elementwise signed-product interaction of the prior role state and current marker features. Parallel prefix composition is equivalent to the serial update. The product arm changes the interaction while holding the parameter and training budgets fixed. [Lean factorial and recurrence identities](CueQuartet.lean)

## Cue transport survives some shifts

Both-correct requires the model to predict each selector world correctly with the distractor held fixed. Each number averages over held source families and three paired seeds.

| Encoder | Short gaps and delay | Long role gap | Long delay | Both long |
| --- | ---: | ---: | ---: | ---: |
| Default GRU | 0.00% | 0.00% | 0.00% | 0.00% |
| Causal dot attention | 95.57% | 80.60% | 95.96% | 79.43% |
| Additive scan | 97.40% | 95.05% | 91.80% | 80.86% |
| Signed-product scan | 99.74% | 95.31% | 97.66% | 85.94% |

For the signed scan under both shifts, seeds reach 90.63%, 84.77%, and 82.42%. The paired gain over additive is +5.08 points [1.43, 8.72], with a tie in one seed. With only retention delay shifted, the paired gain is +5.86 [3.52, 8.33] points and every seed improves. Under a long role gap alone the mean increase is 0.26 points with uncertainty across zero. The latter two contrasts are diagnostics. The registered architecture decision is in the joint band.

Swapping the signed scan's final state with the opposite-selector state costs 4.87 more nats than swapping with the opposite-distractor state in the joint band. The candidate map and readout stay fixed. The dot state also shows a positive 5.39-nat interchange contrast, paired with lower joint both-correct in one seed. This intervention tests what information the trained readout uses from the controlled state. It does not identify a circuit in a native language model.

## The GRU result depends on its retention prior

An exploratory matched control sets the GRU's update-gate bias to four at initialization, giving a zero-input retention near sigmoid(4), as in the two scans. Only that bias initialization changes. The modified GRU scores **100.00%, 95.70%, 99.74%, and 89.71%** across the four bands. Its 89.71% joint result exceeds the signed scan's 85.94% in this follow-up. Swapping the selector state costs **6.00 [5.73, 6.27]** more nats than the distractor sham. The original GRU failure is therefore sensitive to the retention initialization. The comparison leaves compute efficiency and broader recurrence claims open. [PyTorch GRU update equations](https://docs.pytorch.org/docs/2.8/generated/torch.nn.GRU.html)

## What is visible in the state geometry

For each held family, average the two terminal states with selector A and subtract the average of the two with selector B. The distractor contrast averages by distractor instead. Compute both in the normalized 32-dimensional space that the real readout sees. Under the joint shift, the signed scan's selector contrast has mean cosine **0.82** with the readout direction for the two candidate markers. The signed distractor's cosine is **0.25**, versus **0.77** in the additive scan, despite the signed distractor having a larger raw contrast norm. In this model, nuisance information is present in the state while aligning less with the actual retrieval readout. The default GRU's selector contrasts stay near numerical resolution, and rank statistics at that scale are withheld.

![Held pair accuracy and the effect of swapping the selector state versus the distractor state.](../demo/dedicated-cue-state.png)

The generated counterfactual test establishes a cue-transport mechanism with a supplied record map. The ordinary-pretraining and native transfer questions are separate. Neither the sealed Federal panel nor the sealed encyclopedia panel was scored. All fifteen final fits and six geometry replays executed on HPG RTX 6000 nodes, outside Bala. The source audit and smoke checks also completed. A smoke import collision and a geometry-only tensor-method typo were corrected without changing the scope or refitting successful models. [GRU and dot fits](CUE_STATE_PRIMARY_RESULTS.json) · [Additive and signed fits](CUE_STATE_SCAN_RESULTS.json) · [Retention control](CUE_STATE_RETENTION_RESULTS.json) · [Factorial geometry](CUE_STATE_GEOMETRY.json)
