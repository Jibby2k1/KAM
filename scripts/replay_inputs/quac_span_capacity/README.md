# Independent QuAC validation source geometry

The source check uses one exact author validation object with 7,354 turns across 1,000 physical sections. The exact original answer spans replay for 5,867 turns. Equal normalized article titles and equal normalized section text leave 721 independent source groups under the registered rule. The keys are deterministic token blocks. Each distinct question is assigned the blocks that its original contiguous answer touches. This gives an address task on native human-authored questions.

| Key geometry | Original answer pairs | Two exclusive blocks per side | Reviewer-unanimous pairs | Reviewer-unanimous strong pairs |
| --- | ---: | ---: | ---: | ---: |
| 12-token blocks | **712** | **685** | 130 | 65 |
| 12-token blocks, offset by six | 712 | 691 | 126 | 79 |
| 24-token blocks | 708 | 587 | 230 | 46 |

The primary original-answer rule clears the fixed **200/60** source thresholds. Requiring every alternate annotation to give the same target blocks drops the original layout below the overall floor. Sensitivities keep each annotator's span separate. There is no inference, answer score or training outcome in this census. Candidate block width changes the available addresses, and an answer touching two blocks can represent a single contiguous fact.

The remaining source checks are prior Wikipedia lineage and matched conversational context. A later question can require an earlier answer, which may expose a paired target's address. A future geometry assessment needs its own fixed prefix and adequacy audit. The author task separately uses actual conversation and evaluates answer spans. [Exact census](receipts/capacity.safe.json) · [Capture receipt](receipts/capture.safe.json) · [Frozen protocol and generated checks](E515_SOURCE.tar.gz) · [QuAC authors' release](https://quac.ai/) · [Publisher paper](https://aclanthology.org/D18-1241/)
