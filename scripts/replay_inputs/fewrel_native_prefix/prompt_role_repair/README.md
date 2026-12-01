# Explicit semantic role wording on generated canaries

The frozen FewRel reader defaults to the earlier span as subject after pooling. This separate diagnostic compares abstract subject/object language with an explicit role question or two complete candidate assignments. Use the same frozen SmolLM2 model, full batched A/B path and source markup across all arms. The assignment shows both roles together. It has two distinct option orders per source, each repeated for the two equivalent role views. [Locked variants and generated gate](protocol.json) · [Synthetic sentences and meanings](contexts.json)

Ten generated pairs alternate mention order. The unchanged generic prompt solves **0/10** pooled pairs, explicit role phrases **2/10**, and full assignments **1/10**. All three arms solve zero pairs across every raw view. The six-pair advancement gate fails. The 64 additional natural pairs stay sealed before reader scoring. This tests three fixed verbalizations on one model. [Generated metric and checkpoint decision](generated-gate.json)

To replay the fixture, follow the source and model setup in the [parent reader package](../README.md). The parent private work path supplies the original data lock and sound exclusion roster. The selection stage writes new reader-only items for future use, and the canary stage opens only generated role labels.

~~~sh
python3.11 -B repair.py select --source "$READER_SPLITS" --original "$NATIVE_WORK" --work "$NEW_WORK"
python3.11 -B repair.py canary --work "$NEW_WORK" --model "$PINNED_MODEL" --meta "$FEWREL_METADATA"
~~~
