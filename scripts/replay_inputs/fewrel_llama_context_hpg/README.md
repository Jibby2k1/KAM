# Sentence context on the frozen HiPerGator Llama reader

Use the registered original BF16 Meta-Llama-3-8B-Instruct mirror and its original chat template on a HiPerGator RTX PRO 6000. The generated capacity check scored 0/10 generic, 10/10 explicit role and 7/10 complete assignment. It opened the candidate natural inference after the explicit-role gate passed. The checked last-hidden projection recovered all eight generated A/B values and their decisions. [Protocol](protocol.json) · [Job receipt](receipts/hpg-scheduling.txt)

On the same 72 fresh natural FewRel pairs used for the separate SmolLM3 context study, the two readers give the following four-view pooled pair exact match.

| Input | SmolLM3-3B | Llama 3 8B Instruct |
| --- | ---: | ---: |
| Intact sentence and names | 37/72 | 58/72 |
| Sentence with marked names anonymized | 24/72 | 45/72 |
| Marked names and the relation prompt without the sentence | 43/72 | 44/72 |

The Llama intact-minus-names result is **+19.44 points [9.72, 29.17]** conditional on the three fixed families. The SmolLM3 difference is **−8.33 points [−22.22, +5.56]**. The directly paired comparison across readers gives **+27.78 points [11.11, 44.44]** for how much intact context changes accuracy; the largest contribution comes from institution relations. This last interaction was evaluated after both reader results were available. Anonymization reduces accuracy by 13 pairs in each reader; the masking operations change prompt length and surface evidence. The two readers differ in backbone, tokenizer, template and runtime, so the matched inputs identify a reader-level result at this scope. [Llama aggregate](receipts/hpg-aggregate.json) · [Paired interaction](receipts/paired-context.json) · [SmolLM3 comparison](../fewrel_smollm3_context_control/README.md)

Scheduler job 53698671 ran on one Joel Harley GPU for 57 elapsed seconds. This is job wall time including the fixture and model load, separate from a serving-latency benchmark. The archive contains original commands, source commitments, scheduling and aggregate outcomes. Source text, labels and score traces stay in private research storage.

## Replay

Run `python3 verify_public.py` to check the public receipts. To reproduce the comparison, put `build.py` in a private staging directory beside the materialized source layouts `fewrel_role_source` and `fewrel_role_reader` from the upstream FewRel experiments. Point the build script at a fresh private output directory. Copy the frozen scoring and protocol files to the same private output and rebuild the execution seal from their exact SHA-256 values. The included GPU wrapper uses the study's fixed registered model layout; on another authorized installation update only the launch paths and verify the registered model fingerprints before running.

~~~sh
python3 build.py "$PRIVATE_RUN"
python3 score.py fixture
python3 score.py infer --work "$PRIVATE_RUN" --model "$REGISTERED_MODEL"
~~~

The separately preserved paired scripts generate a private per-pair correctness scaffold and verify it against the sealed record order. They rederive the interaction using only the same trained-model traces and fixed reader cases. [Paired scorer](bridge_hpg.py)
