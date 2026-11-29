# Does protected cache reuse improve full Llama decode?

The layer benchmark reduced the matched 4×8K cached attention trace from 3.186 to 1.548 ms after exact parity. A complete request also computes every projection, residual adapter, feed-forward path and vocabulary head. Integrate the attention cache in all 32 backbone layers, preserve the original four live top-four adapters, and compare with Flash using equally preallocated key/value storage. Cache the same original projected adapter keys and values. Run both arms through the same sparse top-four adapter kernel for each incremental position. [Single-layer measurement](CACHED_PROTECTED_DECODE.md#hpg-fidelity-and-latency)

Use the same frozen Llama evidence checkpoint and RTX PRO 6000, with fixed batch one or four and envelope 4K or 8K. On eight frozen prompts per shape, compare each policy's cached vocabulary scores with its own unchanged full-reference prefill. Test both an aligned start 64 positions from the end and a start 11 positions into that tile. Replay the same recorded token sequence in both paths. Check the initial prefix output and every subsequent position. Require at least 99% identical top-one vocabulary decisions and preserve every decision whose reference top-one lead is at least 0.25 logits, for both policies separately. Log all disagreement counts and output errors. The layer benchmark's exact score check and this full-model decision check address different numerical paths.

For shapes that pass, time nine interleaved warmed traces. Separate prefill with cache construction, 64 incremental positions with the vocabulary head, and the complete request. Measure resident and incremental allocated memory. The performance target is at least 3% lower synchronized decode median for protected at four concurrent 8K inputs, requiring the full-model fidelity gate. Reference questions and timed PG-19 inputs are frozen and separate. This comparison is teacher-forced decode, with delivery and tokenization outside the timed request.

## Integrated result

All four shapes missed the locked fidelity gate. Flash preserved every high-confidence reference choice but fell just below 99% overall agreement. Protected changed high-confidence choices in three shapes. Each row covers 952 vocabulary decisions per policy, including aligned and offset starts.

| Batch and width | Flash matches | Protected matches | Protected high-confidence disagreements |
| --- | ---: | ---: | ---: |
| 1 × 4K | 938 / 952 | 936 / 952 | 0 |
| 4 × 4K | 939 / 952 | 937 / 952 | 2 |
| 1 × 8K | 942 / 952 | 936 / 952 | 5 |
| 4 × 8K | 940 / 952 | 935 / 952 | 4 |

The protected maximum absolute vocabulary logit differences were 4.79 to 4.93, versus 0.84 to 1.05 under Flash. The predeclared benchmark stopped before timing. The single-layer speed result remains scoped to identical projected inputs. The next diagnostic compares reference projection inputs, hard route selections and isolated layer outputs from a complete model trace. [Numeric summary](../../results/general_benchmarks_evidence_loss/full-cached-decode-summary.json) · [Original numeric receipts](../../results/general_benchmarks_evidence_loss/full-cached-decode-outcomes.json.gz) · [HPG benchmark](../../scripts/benchmark_kam_full_cached_decode.py) · [Summarizer](../../scripts/summarize_kam_full_cached_decode.py)
