# Does an intact long-document reader use the annotated evidence?

On 19 untouched QMSum test groups, removing the annotated older
evidence raises reference loss by **0.508 nats per token**
compared with removing the exact same number of earlier tokens
from matched parts of the same transcript. The stratified paired
95% interval is **[0.355, 0.667]**. All three source domains have
a positive mean effect. This establishes a causal evidence-use
signal for a frozen Mistral-7B-Instruct-v0.3 reader.

| Official test domain | Independent groups | Annotated minus matched removal | Annotated minus intact |
| --- | ---: | ---: | ---: |
| Academic | 8 | +0.320 | +0.330 |
| Committee | 6 | +0.476 | +1.039 |
| Product | 5 | +0.849 | +0.927 |
| All | 19 | +0.508 | +0.711 |

Values are increases in reference NLL in nats per token. Annotated
removal costs more than the matched sham in **18 of 19** groups.
The primary result averages units, with one query per independent
group and 1,246 reference tokens overall. Product meetings are
grouped by design project, and each Academic or Committee meeting
is its own unit. [Held aggregate and paired intervals](qmsum-native-held.json)

![Effects of erasing annotated and position-matched earlier transcript content on QMSum held groups](../demo/qmsum-native-evidence.png)

## Intervention and source qualification

QMSum supplies human-annotated spans for specific transcript
queries. The tokenizer audit retains **238** intact official test
queries at the selected checkpoint's native 32K context limit
across all three domains. The 8K audit using the earlier Llama
tokenizer retains only **39**, all from Product. The causal test
requires the annotated evidence to finish at least 512 tokens
before the transcript end, and that an exact-length disjoint
counterfactual can be constructed within the same older context.

Use the complete native prompt and unchanged reference, with
fixed positions and token IDs across conditions. Erasure sets
selected input embeddings to zero. The sham erases matched
contiguous regions near the annotated locations and excludes the
annotated spans. The annotated spans are evidence according to
QMSum; the sham can still contain relevant content outside those
annotations. Frozen model weights, token positions, suffix,
and lengths are held fixed. This estimates sensitivity to the
older content under an intervention. The metric is teacher-forced
reference loss, and does not score generated summary quality.

The registered qualification first passes on 12 official
validation groups, with a **+0.403 [0.138, 0.686]** annotated
over matched removal contrast. The same rule then passes on
all 19 eligible independent test groups. The checkpoint is
published as Apache-2.0 and pinned to
c170c708c41dac9275d15a8fff4eca08d52bab71. The dataset
archive is pinned to 83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e.
The original corpus texts are not included with this report.

HPG jobs 55196554, 55197042, 55197107 and 55197324 verify
tokenizer qualification and validation. Jobs 55197420, 55197421
and 55197422 seal, score, and aggregate the test split.
The short direct readout fixture is exact on both scoring shards.

[Validation aggregate](qmsum-native-validation.json) ·
[Tokenizer audit](qmsum-tokenizer-qualification.json) ·
[Official QMSum paper](https://aclanthology.org/2021.naacl-main.472/) ·
[Pinned model](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/tree/c170c708c41dac9275d15a8fff4eca08d52bab71)

[Rank-16 state restoration and equal-width controls](QMSUM_STATE_RESTORATION.md)
