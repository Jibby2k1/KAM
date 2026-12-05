# Does a distant lexical cue transfer from TinyStories to LAMBADA?

The small models learned little usable distant lexical retrieval on this cross-source test. The frozen GRU had the best two-candidate point estimate, but it performed similarly with just the last 16 bytes. Both KAM banks showed almost the same cue response, and neither cleared the prespecified final competence or cue gates.

![Final-word accuracy, sham-minus-cue margin through training, and the equal-position local control](../../../docs/demo/media/lambada-byte-cue-transfer.png)

## The held intervention

Use [publisher LAMBADA](https://aclanthology.org/P16-1144/) from the independently pinned [OpenAI file](https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl). The eligible subset has **210 distinct normalized passages**, including 54 with a cue 32–63 bytes back and 156 with a cue at least 64 bytes back. Each has one earlier occurrence of the publisher's final word and an equal-length, near-distance sham word. Replace one occurrence or the other with the same alternate word while preserving absolute offsets and the final 32 source bytes. Score the true word and an equal-length candidate with the same initial letter. The alternative matches frequency approximately and is not asserted to be a correct completion.

All three originally trained seeds use the same cohort and test at updates 32, 128, 512 and 1,024. The no-retraining design tests transfer from TinyStories to a different corpus. The 129-byte scoring words and inputs have no exact match against any sampled TinyStories training window. The publisher set has been used in other KAM experiments, and this exact-window check does not exclude near duplicates or certify independence at the book level.

The **cue effect** is the true-minus-alternative full-word log-odds margin under the sham edit minus the margin under the cue edit. Positive values mean the replacement matters more when placed at the actual repeated word. The local control keeps the correct absolute positions and uses only the most recent 16 bytes for each target prediction. For every candidate its visible bytes are exactly the same under both interventions.

## Results

| Model | Whole-window two-choice accuracy | 16-byte accuracy | Final cue effect (nats/word) | Paired 95% source-group interval |
| --- | ---: | ---: | ---: | ---: |
| Widened dot | 46.67% | 45.71% | +0.00363 | [−0.00292, +0.01055] |
| Identity KAM | 47.62% | 46.03% | +0.00089 | [−0.00585, +0.00769] |
| Norm-preserving SiLU KAM | 47.30% | 46.83% | +0.00090 | [−0.00584, +0.00768] |
| GRU | 54.92% | 55.24% | −0.000006 | [−0.000019, +0.000006] |

The GRU's full-window accuracy has a **[49.21%, 60.48%]** interval and its full-minus-local gain is **−0.32 [−0.95, +0.32] percentage points**. Every architecture's full-minus-local interval crosses zero. No architecture passes both parts of the native competence screen or the final cue test. Both KAM variants show a small, positive descriptive cue effect at update 512 (**+0.00337** and **+0.00329** nats/word), with all three seeds positive and pointwise intervals above zero. The response does not persist at the registered final age, and the corresponding native word choices are at chance within their intervals. Checkpoint intervals are pointwise and condition on the three fitted seeds.

At the final age, relative to identity KAM, SiLU improves true-word likelihood by **0.00859 [0.00533, 0.01188] nats/word**. Its cue effect differs by **+0.000004 [−0.000374, +0.000373] nats/word**. The small likelihood gain therefore carries no measured gain in use of the edited cue. Disabling the KAM banks changes the cue effect by **+0.00012 [−0.00021, +0.00045]** for identity and **+0.00018 [−0.00014, +0.00050]** for SiLU, with positive meaning the original bank increased that effect. The test compares equally long lexical changes and can still capture grammatical or narrative disruption. It measures one form of natural lexical transfer and leaves broader evidence understanding open.

The accompanying [same-suffix bound](LIMIT.md) gives a stricter benchmark criterion. When both candidate labels are actually verified to flip and the local input is identical, a local deterministic reader must get exactly one of two right. The Lean proof also gives the corresponding binary log-loss floor of log 2. The LAMBADA alternative here is diagnostic, so it does not satisfy that stronger labeling condition.

## Reproduction

The [fixed protocol](PROTOCOL.md), [source qualifier](source.py), [checkpoint runner](score.py), [paired bootstrap](aggregate.py), and [plot script](plot.py) are archived. The [aggregate receipt](aggregate.safe.json) contains fixed-seed effects and 8,192 paired draws summarized over normalized source groups. The original TinyStories weights are specified by the [original score-map study](../tinystories_score_map_pretraining/RESULT.md). HiPerGator source CPU job 54304735, uf-dsi L4 jobs 54304841_0–2, and bootstrap CPU job 54304874 all finished with exit code 0:0. All three scorers passed exact local replay for the three views. Source text, edited passages, and row-level scores stayed on HPG.
