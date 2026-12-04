# Untouched Llama responds to Natural Questions witness removal

On all **52** source-qualified development articles, the verified short answer gets lower likelihood after the annotated witness is removed than after a same-article sham edit. The mean sham-minus-removal difference is **+1.780 [1.355, 2.237] nats per answer token**. The intact-minus-removal difference is **+1.820 [1.388, 2.282]**, with 51 of 52 article contrasts positive. Both intervals resample whole articles with all prompt worlds paired. [Secondary protocol](PROTOCOL.md) · [Exact aggregate](base-reference.safe.json)

| Text condition | Mean gold log likelihood per answer token |
| --- | ---: |
| Intact | −3.4565 |
| Same-article sham | −3.4965 |
| Annotated witness removed | −5.2761 |

The model receives the same target words in each condition. Each token’s likelihood is conditional on all previous target words. This checks whether the exact prompt and source can elicit evidence-sensitive answer scores in the pretrained model. Ordinarily generated answer accuracy and the matched-adapter intervention remain separate outcomes. [Source qualification](../SOURCE_QUALIFICATION.md) · [Matched development design](../PROTOCOL.md)

HPG job `54136387` used one RTX Pro 6000 GPU under UF-DSI and completed in 60 seconds. The worker verified the archived base model and six paired training identities, installed no adapters, and evaluated the 156 registered presentations. The safe aggregate SHA-256 is `524c48bf70c2dd2511adc38a91d39935c6d7a8df7c4d925821544836710ac9b6`. The stored result contains aggregate scores only. [Worker](run_base_reference.py) · [Fixture](fixture_base_reference.py) · [Slurm batch](reference.sbatch)
