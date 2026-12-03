# Pre-query relay nomination under the original causal mask

The fixed single-row interchange experiment measured 12 sites on 64 generated two-record families. Each family supplied two possible drawer queries in two counterfactual worlds, for 256 views. The untouched Meta Llama 3 8B Instruct checkpoint used the original causal mask and exact forced SDPA MATH BF16 path at every site. Stock chose the correct code among the two candidates on all four views in **64/64** families, above the floor of 48. The unrestricted vocabulary winner produced **0/64** all-four successes. The outcome is therefore restricted two-code preference.

All **12/12** sites passed the recorded technical geometry checks. **0/12** reached the registered one-logit floor for the pooled donor factor $M$. The largest $M$ was **0.13666 logits** at pre-layer 8, row 23, using the zero-indexed registered coordinates. The two query means were 0.13086 and 0.14246. This site's active-minus-global-signed and active-minus-block sham effects were +0.12268 and +0.12628 logits. Five sites exceeded both controls on pooled $M$, and four had positive $M$ for both query types. Every site's active intervention and both shams had **0/64** strict all-four donor-following families. These comparisons describe the fixed nomination panel.

The registered decision selected **no site**. The separate E585 confirmation remains closed, with its assessment unopened. A single-row search bounds what the selected edits achieved in this panel. The proof package gives a concrete reason why joint relay effects remain a distinct question. [Distributed relay counterexample](../distributed_relay_coalitions_lean/README.md)

The earlier causal-mask assessment uses a different estimand. It establishes a surviving restricted preference under a direct-read cut. E592 holds the original mask fixed and changes one residual row with a counterpart-world donor. [Physical-mask assessment](../two_record_mask_assessment/RESULT.md) · [Original-mask identifiability proof](../relay_intervention_identifiability_lean/README.md)

## Source and verification

The [exact original nomination aggregate](nomination.safe.json) is SHA-256 `f028c3f65f0723b7b94b90f6c99f4165fdbeb0f01f060acf2fb91d22a5c09122`. It contains site-level summaries and whole parent commitments. An [independent check](independent-check.safe.json) verifies all 12 dispositions, the fixed gates, the exact $M+H$ identity and every reported sham difference. Use Python 3.11.

```sh
python3.11 -B verify_result.py | cmp - independent-check.safe.json
(cd stage-v2 && shasum -a 256 -c E592_STAGE.sha256)
```

The [frozen grader and generated checks](stage-v2/README.md) use the pinned E586 and E587 source dependencies identified there. The original grader v1 stopped before key access when the effective device cap fell below the preregistered ceiling. Grader v2 admits the smaller effective device cap and still enforces the registered ceiling and both measured peak bounds. The original nomination protocol, all denominators, and all scientific gates replay unchanged. The independent public result check requires only the aggregate shipped here.
