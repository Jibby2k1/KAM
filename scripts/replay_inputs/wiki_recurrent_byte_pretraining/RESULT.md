# Recurrent memory ties a short local mixer on native next-byte prediction

On the held WikiText-103 byte tape, recurrence improved widened dot by **0.03034 nats/byte** over the 16-lag mixer with a shared embedding bottleneck. All three seeds favored recurrence, and the seed-paired interval of **[−0.03524, −0.02544]** passed the registered gain criterion. Resampling articles with the fits fixed gives **[−0.03238, −0.02838]**. The uncompressed six-lag mixer was stronger. The recurrent-minus-six-lag difference was **+0.00320 [−0.01357, +0.01998] nats/byte**. An order-five count model trained on the same observed byte targets beat all nine neural configurations. The data provide a native prediction comparison at the tested scale and budget.

![WikiText likelihood over training, comparison with counts, and matched older-word interventions](../../../docs/demo/media/wiki-recurrent-byte-learning.png)

## What the three paired fits learned

| Attention score | Six-lag local mixer | 16-lag bottleneck mixer | GRU |
| --- | ---: | ---: | ---: |
| Widened dot | 1.78919 | 1.82273 | 1.79240 |
| Identity KAM | 1.79619 | 1.82837 | 1.79593 |
| SiLU Q/K KAM | 1.79385 | 1.83017 | 1.79605 |

Entries are negative log likelihood in **nats per byte**, with lower values preferred. The widened-dot finalists correspond to **2.5813**, **2.6297**, and **2.5859 bits per byte**. The count baseline gives **1.35819 nats** or **1.9595 bits per byte** after choosing its order on validation. It uses a different model and a different compute/storage budget. Both local and recurrent estimates refer to newly fitted models, using 16.78 million byte targets from article-bounded windows. Test contains 1,272,448 targets across 61 articles. The source is a historical public benchmark held out from these new fits.

At step 1,024 the wider-dot six-lag mixer averages **1.9844** nats/byte versus **2.0179** for recurrence. By step 4,096 the two are close. Holding front end and initial weights fixed, switching KAM's query and key inputs from identity to norm-preserving SiLU changes final loss by **−0.00234 [−0.01336,+0.00868]**, **+0.00179 [−0.00813,+0.01171]**, and **+0.00011 [−0.00846,+0.00869]**, respectively. The intervals cover zero in all three front ends. [Age trajectories, held articles, and seed-paired intervals](summary.safe.json) · [Setup and Lean rank bound](METHODS.md)

## Older-word evidence barely changed the recurrent contribution

On 1,016 held matched words, editing the earlier cue rather than a comparable nearby word adds **0.00169 nats per target byte** for recurrent widened dot and **0.00149** for the 16-lag mixer. The recurrent advantage in this response is **+0.00019 [−0.00147,+0.00185]**. These estimates compare the same target words with the most recent 16 bytes fixed. Each model's exact last-16-byte predictions were identical across the edit conditions. At the final checkpoint the mean recurrent contribution distance after editing the older cue is approximately **0.0000006**, against a mean state norm of **4.72**. The six- and sixteen-lag front contributions are identical across the edits by their input support. The decoder can still attend to older raw token positions.

Swapping the clean contribution into the edited context at the target positions changes loss by **−0.00000261 [−0.00001456,+0.00000935]** nats per byte versus leaving the edited pass untouched. The reciprocal swapping direction changes loss by **+0.00000194 [−0.00001787,+0.00002175]**. Moving the same vectors to earlier positions perturbs another contribution and can change its prediction even when the intended target-position swap changes little. Both the unpatched and earlier-position comparisons are retained in the receipts. These experiments find small model-level cue responses and no robust extra response from recurrence at this scale.

The exact fitting tape contains **27,293** target-word starts with the registered older lexical proxy. The complete words comprise **1.085%** of the ordinary training byte targets. This is an availability measurement for lexical repetition, with no estimate for the total prevalence of useful long context. [Training-source cue census](train_cues.safe.json) · [Matched cue protocol](CUE_PROTOCOL.md)

## What happens when the GRU can only see recent bytes?

In 1,024 held article windows, recomputing only the recurrent contribution using its last 16 bytes changes final widened-dot mean NLL by **−0.000018 [−0.000116,+0.000080]** nats/byte. With a 32-byte cap the mean change is **−0.00000629 [−0.00001201,−0.00000057]**, a small improvement. The first 16 targets replay exactly under both caps. Exact clipping leaves surrounding attention access to all original bytes and is measured conditional on the fixed trained weights. Older recurrent state accounts for little of the held ordinary prediction outcome under this intervention. [History protocol](HISTORY_PROTOCOL.md)

![Cue-induced state distances and likelihood changes under 16- and 32-byte recurrent history caps](../../../docs/demo/media/wiki-recurrent-byte-geometry.png)

## Reproduction

The public release contains the model, source, score and figure code. Article text, source windows, and trained weights remain private. The frozen source can be constructed with the published article parser and the archived file hashes. Verify `SOURCE.sha256`, `CPU_SOURCE.sha256`, `CUE_GPU.sha256`, `HISTORY.sha256`, and `TRAIN_CUES.sha256` for the respective stages. Build a fresh private fit stage consistent with [owner-side provenance](SOURCE_METHOD.md), then use the checked launcher for each step. The fit and outcome receipts record fixed seed pairs, tape and array hashes, all checkpoint ages and exactly matched train exposures. For the aggregate replay, run `python -B report.py rows.safe.json.gz reproduced.json`, then `python -B plot.py reproduced.json count.safe.json wiki-recurrent-byte-learning.png` and `python -B plot_geometry.py reproduced.json wiki-recurrent-byte-geometry.png`.

The generated task gave recurrence a clean supervision signal for retrieving the older field and showed both transfer and a learned causal pathway. Ordinary byte prediction here gave a different result. At this size and exposure, the uncompressed short mixer shares the gain over the wider bottleneck mixer. [Generated variable-gap study](../variable_gap_binding/RESULT.md)
