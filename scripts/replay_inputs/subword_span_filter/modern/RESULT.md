# Locked retained-record transfer to 2024–2025 FOMC minutes

The [book comparison](../RESULT.md) froze a two-token memory filter on OpenStax development text. This replication carries over its whole fit, including every comparator's scalar. The test uses all 16 regular meeting minutes from 2024 and 2025, published after the pinned DistilGPT-2 revision. Exact paragraph duplicates are excluded within the new corpus and against 16 older FOMC minutes. Exact 129-subword overlap is checked against the earlier minutes and existing subword tapes. Each meeting contributes 12 windows on the filtered tape. Joining the retained paragraphs can remove intervening text, so these results apply to the filtered meeting excerpts. Near-duplicate templates can remain. [Registered replication](REPLICATION.md) · [Inherited fit receipt](fit-seal.json) · [Source and overlap receipt](source-receipt.json) · [Federal Reserve minutes](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) · [Pinned decoder revision](https://huggingface.co/distilbert/distilgpt2/commit/2290a62682d06624634c1f46a6ad5be0f47f38aa)

| Year | Scored subwords / meetings | Decoder-only perplexity | Fresh-cache perplexity | Retained-record perplexity | Gain over fresh cache | Gain over tuned independence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024 | 6,144 / 8 | 32.77 | 28.69 | 27.29 | 0.05000 [0.03501, 0.06501] | 0.02940 [0.01993, 0.03850] |
| 2025 | 6,144 / 8 | 32.77 | 29.12 | 28.03 | 0.03833 [0.02618, 0.05186] | 0.02488 [0.01766, 0.03249] |

Gains are reductions in nats per subword. Intervals resample meetings within a year, paired across models. Both years clear the registered robustness gate. Retaining the record reduces loss by 0.01765 and 0.01742 against independent coupling at exactly the same gate. Its average extra mixture mass is 1.99% and 1.81%. Every unsupported position stays exactly at the fresh baseline. [Full held results](summary.json)

When a stored record contains both correct tokens, retaining the record reduces loss by 0.39140 and 0.34930 on those 906 and 822 targets. When the correct second token appears only in a record incompatible with the observed first token, the filter raises loss by 0.08751 and 0.06597 on those 51 and 43 targets. These subgroups use the held target to explain the result. The prediction rule always uses only earlier observations. The shared direction of these effects across books and minutes supports the mechanism. Its size on other genres and applicability to learned pretraining remain open.

## Reproduction

The tape audit verifies 67,762 causal record successors and 64 brute-prefix fixtures, with no exact held-window overlap. HPG job **54366539** completed in 22 seconds on one UF DSI L4. CPU replay from official HTML and the same frozen probabilities matches all seven compared output files byte for byte. [HPG receipt](hpg-job-receipt.txt) · [CPU replay receipt](cpu-replay.txt)

Place the listed new minutes and captured Federal Reserve calendar under a fresh work directory's `raw/` with their official filenames and `calendar.htm`. Keep the older minutes in a separate raw directory. The calendar can change as the Federal Reserve adds meetings, so the calendar digest identifies the original capture. Selected membership and raw minute digests are in the source receipt. Copy `REPLICATION.md` to the work directory and link the pinned decoder files as described in the primary run. From this directory, with the prior input directories from the primary replay still available, run:

```sh
export PYTHONPATH=..:../../subword_occurrence_write:../../subword_expert_cross
python modern.py prepare "$work" "$primary" "$occurrence" "$cross" "$older_minutes_raw"
for year in 2024 2025; do
  python ../frozen_span_lm.py "$work" "$year" --device cuda --threads 2
done
python modern.py score "$work" "$primary" "$occurrence" "$cross" "$older_minutes_raw"
```

This replay requires Beautiful Soup for HTML parsing. It has no calibration stage.
