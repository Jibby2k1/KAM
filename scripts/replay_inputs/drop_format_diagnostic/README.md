# E152 · DROP response formatting

This diagnostic preserves the original official E144 result. The same responses are rescored with a parser frozen before any completion or author reference was opened. It accepts a signed decimal when it is the complete response, or when it is the only distinct bounded number in the response. Multiple values and compact composite notation produce no answer. Every source completion hash was verified first. The original official EM and F1 were then recomputed and matched exactly in all seven checkpoints. [Frozen diagnostic](PROTOCOL.md) · [Custody receipt](receipts/custody.json)

| Reader | Original official EM | Strict signed whole response | Unique scalar anywhere | Hindsight any matching value |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama, 256 | 0/256 (0.00%) | 0/256 | 26/256 (10.16%) | 89/256 (34.77%) |
| KAM, 768 paired seed–case responses | 2/768 (0.26%) | 0/768 | 87/768 (11.33%) | 314/768 (40.89%) |
| Dot, 768 paired seed–case responses | 2/768 (0.26%) | 2/768 (0.26%) | 119/768 (15.49%) | 298/768 (38.80%) |

The unique-number parser recovers a measurable fraction of correct numerical values lost by whole-response grading. Its coverage is 53/256, 158/768 and 200/768 respectively. Many responses carry several distinct values. Hindsight credit includes a matching value anywhere in the response and can credit incidental values. It cannot select an answer at inference. The KAM/dot ordering reverses under that hindsight measure, so the parser comparison alone does not establish a retrieval or reasoning advantage. [Pooled and per-checkpoint counts](receipts/aggregate.json)

The 32-token cap was reached in 142/256 untouched, 309/768 KAM and 289/768 dot responses. Of the correct unique extractions, 24/26, 87/87 and 115/119 respectively came from responses recorded as ending at EOS. Formatting therefore matters even among responses that terminate before the cap. The base config declares EOS token 128001. The exact effective generation-config EOS list was never attested, and the endpoint records contain only stop categories and generated-token counts. [Stop audit](receipts/aggregate.json)

A fresh format test should compare the original short-answer instruction against explicit number-only wording. Run a single matched 96-token greedy trajectory for each wording, score its 32-token prefix and its full response, and record the effective EOS IDs and actual first stop token. This measures prompt and budget effects separately under official grading and the unchanged numeric diagnostics. Use previously unscored passage components, with E144 prompt components excluded. No new prompt or forward was run in E152.

## Reproduce

Run `python3.11 -B verify_public.py` for the count-only arithmetic, parser fixtures and immutable-file checks. The exact `analyze.py` full replay needs the independently retained authenticated E144 run, stage and local gold file, plus the pinned base model config. It checks all of those files before opening source values. An independent copied-source replay reproduced both public-safe receipts byte for byte. The package contains no individual completion, source question, author answer, case ID, raw numerical value or model tensor. [Independent replay](receipts/independent-replay.json)
