# OpenBookQA source and untouched development benchmark

The source verifies all **500 official test questions** and **500 official development questions** against the publisher's Additional annotations. All **1,326** originating-fact bank entries are checked. Each test question is retained in its original A–D order. The frozen split groups connected source facts and normalized question surfaces, leaving **358 development questions in 297 groups** disjoint from **415 test groups**. The published single-answer accuracy rule scores one selected letter per question. The no-context baseline that always emits A scores **138/500** from publisher test labels.

Untouched Llama scores **272/358 (75.98%)** on the disjoint development role. Its four-choice conditional NLL is **0.89596** nats, below the uniform value of **1.38629**, with zero highest-logit ties. These satisfy the frozen 40% and NLL criteria. Inference uses 46 full B8 physical batches on a Joel HiPerGator RTX PRO 6000 in job `53766464`, which completes in 42 seconds with exit `0:0`. The isolated CPU grade verifies the inference seals before reading the local development key. The generating facts are used to group questions and stay outside all standard prompts.

The full test is materialized locally for the separate seven-checkpoint reader. Test scores await the held inference release. Published contents consist of code, checksums and aggregates. The OpenBookQA source rows, tokenized prompts and answer keys remain in their designated research custody.

[Source qualification](source-safe.json) · [Untouched development grade](development-aggregate.json) · [Frozen benchmark protocol](source-stage/PROSPECTIVE.md) · [Reader and grade handoff](reader-stage/GPU_HANDOFF.md) · [Checksums](SHA256SUMS)
