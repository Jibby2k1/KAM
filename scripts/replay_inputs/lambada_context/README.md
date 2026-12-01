# LAMBADA final-word accuracy and context use

All three readers reach about **72%** greedy final-word accuracy with full context and about **31%** when attention can see only the last 32 context tokens. The paired full-context KAM-minus-dot effect is **−0.01 [−0.48, +0.45]** percentage points. The KAM-minus-dot effect on the full-versus-local accuracy gain is **−0.31 [−0.94, +0.31]** points. The registered two-point architecture gate and context-specific gate both miss. [Aggregate](receipts/aggregate.json) · [Protocol](PROTOCOL.md)

| Reader | Full accuracy | Full word PPL | Full token PPL | Last-32 accuracy | Last-32 word PPL | Last-32 token PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched Llama | 71.86% | 3.105 | 2.457 | 31.36% | 220.772 | 72.431 |
| KAM, three matched fits | 71.93% | 3.274 | 2.563 | 31.55% | 190.370 | 64.397 |
| Dot, three matched fits | 71.94% | 3.302 | 2.580 | 31.25% | 190.996 | 64.565 |

Full word NLL differs by **−0.00839 [−0.01678, +0.00048] nats per word** for KAM minus dot. Full access adds **40.50 / 40.38 / 40.69** greedy accuracy points for untouched, KAM and dot. Word perplexity is the exponential of the average sum of target-token losses per word. Token perplexity uses 6,494 target tokens as the denominator. The paired evidence covers 5,153 official passages and 5,151 exact normalized duplicate groups. The scorecard reports each aggregate perplexity as the exponential of mean loss over matched predictions. [Registered upstream task and metrics](https://github.com/EleutherAI/lm-evaluation-harness/blob/d6de81643928d653435c431bae19945d41d32520/lm_eval/tasks/lambada/lambada_openai.yaml)

The two access conditions preserve token IDs, absolute positions, physical shape, and causal teacher forcing on identical target tokens. The local route hides earlier context as keys in every backbone attention layer and in the dot adapter. The implementation uses shared explicit Boolean masking for both paths. Generated GPU comparisons verify equal selected targets and bound likelihood differences against the historical full path. Mutating hidden early tokens leaves local target logits bitwise unchanged, and mutating future gold tokens leaves earlier logits bitwise unchanged.

Two independent downloads and parsers reproduce all 5,153 original OpenAI rows in order. The three registered adapter-fit corpora contain zero exact normalized complete benchmark passages under the defined scan. The source provides no verified book identities or pretraining data scope. This is a native discourse test with short individual passages and an access intervention. [Original LAMBADA study](https://aclanthology.org/P16-1144/) · [Dataset release](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4) · [Adapter-fit overlap receipt](receipts/overlap-counts.json)

HPG job **53731697** completed in **8 min 16 s** using one Joel RTX PRO 6000. The generated shape and resource checks completed before benchmark access. Exact private per-case metrics were independently authenticated before grading. The publication includes numeric aggregates, stage hashes and code. [GPU accounting](receipts/slurm-accounting.txt) · [Stage notes](gpu-design/README.md)

Run `python3 -B verify_public.py` to verify pinned content, score denominators, fixed gates, and reported aggregate arithmetic.
