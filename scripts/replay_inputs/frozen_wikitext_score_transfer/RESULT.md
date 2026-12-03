# Frozen score-direction transfer to human-written WikiText

Six frozen TinyStories byte decoders carry their already selected affine and non-affine coefficients into 128 human-written Wikipedia article excerpts. The edit uses the first contextual head and the terminal query of each 128-byte prompt. Both arms inherit the same eligible input, original native attention, suffix and budget. This measures generalization of the two fixed directions from their original TinyStories adaptation. Neither cohort trains the archived models during this comparison.

## Held comparison

| Arm | NLL, nats per byte | Next-byte accuracy |
| --- | ---: | ---: |
| Stock | 2.871107 | 39.45% |
| Affine | 2.873134 | 39.58% |
| Non-affine residual | 2.876682 | 39.19% |

Positive contrasts favor the residual. The six fixed checkpoints have equal weight. Intervals use 20,000 shared whole-article draws with adjusted 1.25th and 98.75th percentiles.

| Contrast | Mean gain | Adjusted interval |
| --- | ---: | ---: |
| Affine minus residual NLL | −0.003549 | [−0.014162, +0.005539] |
| Stock minus residual NLL | −0.005576 | [−0.015215, +0.001923] |

The registered transfer gate requires both lower bounds above +0.001 nats per byte, all twelve model-component validity cells at or above 122 out of 128, and stock competence. Every validity cell completes 128 out of 128. All stock models beat uniform by the required margin, and pooled stock beats the causal add-one byte-unigram reference at 4.115991 nats per byte. The two paired effects fail the practical transfer gate. Their intervals admit effects on either side of zero.

The residual's stock comparison is −0.011203 nats in T-KAM-F and +0.000052 in T-WIDE, descriptively. The average symmetric predictive KL is 0.006083 in T-KAM-F and 0.0000117 in T-WIDE, both relative to each architecture's own frozen stock. Those are distinct checkpoint packages with different suffixes. This summary does not identify the contribution of a memory route by itself.

## Source and fidelity

The publisher's official WikiText-103 test supplies 62 articles and all were used in an earlier project evaluation. It could not provide the 128 previously unused article components registered for E718. E720 therefore used a separately frozen **project-held role from publisher training shard 1**. Exact title and body identity, previous project article roles and arbitrary 129-byte overlap were checked against the named immutable archives. The scope is that source and its explicit exclusions. [Pinned publisher revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)

The parent TinyStories experiment selected both coefficients using adaptation labels only. Every first-layer replay uses the same ordinary-native FP32 path and matches original stock bitwise. The independent generated admission and held issue checks authenticate the stock and fixed ordinals. The first E720 source launcher passed a path where a digest was expected and stopped before opening excerpts. The corrected launcher preserved the approved source, coefficients and rubric. All excerpts, label bytes and raw scores remained on HiPerGator. [Backend amendment](BACKEND_AMENDMENT_E720.md) · [Pooled grade and commitments](assessment.safe.json)

| HiPerGator step | Job |
| --- | ---: |
| Qualified exact source | 53985187 |
| Released sealed local worker | 53986667 |
| Joel RTX PRO 6000 physical replay | 53986929 |
| Independent owner-local CPU grade | 53986930 |
