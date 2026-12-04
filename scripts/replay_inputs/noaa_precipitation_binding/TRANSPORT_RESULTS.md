# Ordinary decimals fix single-record reading on the NOAA development panel

The frozen Llama reader answered every target-only query correctly in both option orders when measurements were written as ordinary decimal numbers and answers were labeled A/B. With all four records present it answered 61 of 112 presentations correctly and recovered zero complete diagnostic contexts. Literal Yes/No improved performance with the full packet, reaching 74 of 112 presentations and zero complete diagnostic contexts in the prespecified ordinary-decimal cell. All three competence criteria for that cell failed. [Prospect and decision rules](READER_TRANSPORT_PROSPECT.md) · [Aggregate HPG receipt](noaa-reader-transport.safe.json)

## Diagnostic contexts

Each cell contains 14 natural four-query contexts. Each query appears in both answer orders, for 112 presentations per cell and evidence condition. A complete context requires all four queries to be correct in both orders. Ties count as failures.

| Measurements and answers | Target-only presentations | Full-packet presentations | Target-only complete contexts | Full-packet complete contexts |
| --- | ---: | ---: | ---: | ---: |
| Spaced digits, A/B | 84/112 | 62/112 | 0/14 | 0/14 |
| Spaced digits, Yes/No | 86/112 | 70/112 | 2/14 | 0/14 |
| Ordinary decimals, A/B | 112/112 | 61/112 | 14/14 | 0/14 |
| Ordinary decimals, Yes/No | 90/112 | 74/112 | 0/14 | 0/14 |

Ordinary decimals and A/B also reached 112/112 target-only presentations on 14 independent natural filler contexts within development. On full packets it reached 61/112 and zero complete filler contexts. The exact typed evaluator agreed on all 112 evidence endpoints. The target-only test establishes that this reader can interpret the numeric threshold when it has one record in the decimal A/B format. The full-packet deficit includes the effects of additional tokens, competing records, and sensitivity to option order. The comparison varies these together, so it leaves the cause of the full-packet deficit open.

The decimal Yes/No target only scored 34/56 in the forward order and 56/56 in reverse. With the full packet, these fell to 33/56 and 41/56. The full-packet margin fell by 2.80 logits on average relative to target-only, with a pointwise whole-context 95% interval of [−3.67, −2.00]. Across the four station–date scopes in that cell, full-packet both-order accuracy ranged from 0/14 to 13/14. The receipt exposes every order and scope, including actual token preferences and ties.

## Decision and reproduction

Close this natural transfer design at its development competence gate. The preregistered cell remained below 12/14 target-only contexts, 10/14 full contexts and 101/112 full presentations. All four cells scored zero full diagnostic contexts, so the successful single-record control is a useful diagnostic but no output format clears the full-evidence step. The independent NOAA role remains unopened and the result concerns this frozen reader and presentation design. [Original competence stop](READER_DEVELOPMENT_RESULTS.md) · [Earlier two-pass mirror diagnostic](FORMAT_RESULTS.md)

HPG L4 worker `54079041` evaluated all 1,792 presentations with a pinned model and exact token geometry. The worker scores were sealed at `f71edad375999ba142436aa10d39b08f2a7d4580812b00d17005e94e13df9f98` before the separate CPU owner job `54080245` authenticated the answer key and produced the aggregate. [Render and run](TRANSPORT_RUN.md) · [Owner reduction](TRANSPORT_REDUCTION.md)
