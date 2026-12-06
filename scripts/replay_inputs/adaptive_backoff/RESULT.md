# Prefix-only backoff does not improve the stronger decoder consistently

Hard retention predicts the next token from old records that match the last observation. An independent read uses the same record weights but keeps the old successor histogram even when a record missed the first token. On previous tests, adding a little independent probability helped weak decoders and often failed on the stronger frozen decoder. We asked whether prediction-time features can tell the stronger decoder when to add it. [Current and previous decoder crossover](../gate_factorial/RESULT.md) · [Registered design](PROTOCOL.md)

Every arm uses the same frozen DistilGPT-2, lexical record scores, fresh-cache gate and previous-record retention multiplier. The learned router can add up to 25% of the independent prediction. It sees current entropy and top-logit margin, previous posterior and match mass, the distance between the two successor distributions, the number of distinct successors, and two features from the decoder's own predicted log-loss tradeoff. Matched controls see entropy and margin alone or record support alone. All gates fit on **21,760** economics targets and select their ridge penalty on **7,680** philosophy targets. A stronger constant baseline fits its one fraction directly on philosophy and selects **2.9689%**. The no-fit policy selects its fraction per row by treating the frozen local distribution as the teacher. [Fit seal](fit-seal.json)

## Held outcomes

| Held cohort | Scored targets | Zero-backoff PPL | Tuned constant PPL | Learned PPL | No-fit teacher PPL | Learned gain vs. constant | No-fit teacher gain vs. constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 FOMC minutes | 10,752 | 28.1195 | 28.1285 | 28.1231 | 28.1536 | +0.000191 [0.000126, 0.000253] | −0.000891 [−0.001318, −0.000403] |
| Pooled books | 33,792 | 57.2033 | 57.1910 | 57.1933 | 57.1785 | −0.000040 [−0.000126, 0.000027] | +0.000219 [−0.000009, 0.000462] |

Gains are reductions in nats per subword. The paired intervals resample seven meetings or contiguous book blocks, stratified by title for the pooled result. **Neither policy clears the registered gate.** The learned policy's advantage over the tuned constant on the minutes is too small relative to the 0.0005 criterion, and no backoff is better than either. The learned policy changes the result versus the support-only control by +0.0000025 on minutes and −0.0000016 on books. Its chosen fraction is close to **1.21%** on nearly all supported examples. Full results include individual books, entropy-only controls, hard and independent likelihood, and the hindsight endpoint diagnostic. [Numerical results](summary.json)

The fixed roster comprises all seven 2026 FOMC minutes available through October and intact passages from *Wuthering Heights* and *The War of the Worlds*. There is no exact held-window overlap at 129 subwords with eligible original training/development passages or earlier project tapes. The minutes postdate the pinned model. Book exposure during its original pretraining is possible. [Source and held roster](source-receipt.json) · [Federal Reserve calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) · [Brontë](https://www.gutenberg.org/ebooks/768) · [Wells](https://www.gutenberg.org/ebooks/36)

![Matched loss, policy doses, and the failure of teacher slope to rank gains consistently](../../../docs/demo/media/adaptive-backoff.png)

## Why the teacher rule can fail even when its calculation is exact

For correct-token probabilities $R(y)$ and $I(y)$ from the two endpoints, using independent fraction $a$ gains $\log(1+a(I(y)/R(y)-1))$ over hard retention. The actual $y$ is unknown when choosing $a$. The no-fit rule takes the expectation under the local decoder $D$. Its slope at zero is the sum of $D(v)(I(v)/R(v)-1)$ over unique stored successor tokens $v$. All other terms are zero because the two reads agree outside that set. The weighted derivative decreases with $a$, so bracketed search finds the constrained best fraction under the teacher, or selects zero when its initial slope is nonpositive. Lean checks both the support restriction and derivative order. [Lean proof](AdaptiveBackoff.lean) · [Axiom audit](lean-verification.txt)

The teacher's predictions can put too much weight on undoing a hard match. The two highest slope bins, frozen on development, get **+0.00709 and +0.00360** nats per subword from 3.125% backoff in pooled book rows, and **−0.00256 and −0.00660** in the minutes. The no-fit adaptive policy recovers **0.06159** nats on 63 minute rows whose recorded correct continuation comes only from a discarded record. It loses **0.00976** on 1,732 minute rows where a single record can support both tokens. Weighted across all minute targets, the latter cost dominates. A hindsight policy that sees the label and can choose either zero or the 25% cap has only **0.00046** nats per subword of headroom over hard retention on the minutes. This is the ceiling for that bounded rowwise comparison. It leaves other emissions and changes to the decoder open. [Calibration and support effects](summary.json)

## Verification and replay

FP32 decoder logits are captured on HiPerGator. Dev job **54370143** completed in 20 seconds and held job **54370364** completed in 20 seconds, both on a UF DSI L4. The fit seal was written and verified before sending the held tapes. CPU replays match the entire fit seal and held summary byte for byte. The fixture matches the duplicate-collapsed slope to a full-vocabulary sum, checks that changing the unobserved target changes loss while leaving routing features fixed, and verifies exact equality at unsupported positions. The held source audit checks **239,923** successor coordinates and **292** brute-prefix and future-edit queries. [Dev job receipt](dev-job-receipt.txt) · [Held job receipt](held-job-receipt.txt) · [Replay receipt](cpu-replay.txt)

Use the same tokenizer, original OpenStax roles and earlier tapes as the [gate crossover](../gate_factorial/RESULT.md). Copy the protocol to a fresh run root, put the raw 2026 pages and fixed calendar under their official names in the raw directory, with the books as 768.txt and 36.txt, and provide the pinned DistilGPT-2 model files in the model directory. From this script directory:

```sh
export PYTHONPATH=../retained_cross:../retained_joint:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross
python capture_adaptive.py fixture
python prepare_adaptive.py "$run" "$gate" "$tokenizer" "$original_openstax" "$additional_openstax" "$joint" "$cross" "$occurrence" "$experts" "$span" "$modern"
python capture_adaptive.py dev "$run" --device cuda
python adaptive_fit.py fit "$run"
python capture_adaptive.py held "$run" --device cuda
python adaptive_fit.py score "$run"
python plot_adaptive.py "$run" "$run/adaptive-backoff.png"
```
