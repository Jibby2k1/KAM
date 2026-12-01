# E153 · DROP wording and generation budget

**Number-only wording raised official exact match from 0.00–0.26% to 47.92–49.22%.** All number-only responses were identical at 32 and 96 tokens. KAM finished 0.78 percentage points above matched dot attention in the fixed number-only/96 cell, with a paired 95% interval from −3.13 to +4.95 points. The architecture comparison was inconclusive. [Aggregate scores](receipts/aggregate.json) · [Independent audit](receipts/completion-audit.json)

## Held results

Each cell reports official EM, official F1, and strict signed whole-answer accuracy as percentages. KAM and dot each average three paired seeds on the same 128 publisher-development components. Untouched Llama is one checkpoint.

| Instruction and token cap | Untouched Llama EM / F1 / strict | KAM EM / F1 / strict | Dot EM / F1 / strict |
| --- | ---: | ---: | ---: |
| Short answer, 32 | 0.00 / 5.80 / 0.00 | 0.00 / 7.05 / 0.00 | 0.26 / 9.02 / 0.26 |
| Short answer, 96 | 0.00 / 7.16 / 0.00 | 0.00 / 8.40 / 0.00 | 0.26 / 10.40 / 0.26 |
| Number only, 32 | 49.22 / 58.52 / 40.63 | 48.70 / 59.22 / 40.36 | 47.92 / 57.27 / 38.28 |
| Number only, 96 | 49.22 / 58.52 / 40.63 | 48.70 / 59.22 / 40.36 | 47.92 / 57.27 / 38.28 |

At 96 tokens, number-only wording raised official EM by 49.22 points for untouched Llama, 48.70 for KAM, and 47.66 for dot. Their paired 95% intervals were [40.63, 57.81], [39.84, 57.29], and [39.06, 55.99] points. Untouched Llama cleared its 25% EM and 20% strict competence thresholds and its +10-point wording gate. Official DROP normalization and strict signed Decimal comparison have distinct rules. The strict metric requires a single signed numeric answer with no additional text after trimming whitespace. [Machine protocol](source/stage-v1/protocol.json) · [Author scorer](source/stage-v1/official_drop.py) · [Signed parser](source/numeric_diagnostic.py)

Extending the short-answer cap from 32 to 96 improved F1 by 1.37, 1.35, and 1.39 points for untouched Llama, KAM, and dot. The cap change yielded zero EM and strict-accuracy gains for all three arms. Across 896 short-answer outputs, budget hits fell from 424 to 6. All 896 number-only outputs had already reached their recorded EOS at or before step 32, and their token lists and decoded text were exactly equal at both caps. The untouched model missed the +5-point numeric-cap EM gate. Standalone 32-token latency was unmeasured because the 32-token cells use prefixes of the 96-token trajectories. [Independent EOS and cap audit](receipts/completion-audit.json)

KAM minus dot in the fixed numeric/96 cell was +0.78 points in EM, +1.95 in F1, and +2.08 in strict accuracy. The EM point estimate missed the registered ±3-point practical threshold and its interval crossed zero and both practical margins. [Registered decision and paired intervals](receipts/aggregate.json)

## Scope and provenance

The evaluation uses 128 scalar-answer questions from distinct DROP publisher-development components. A separate 24-component set admitted the timing path. Both panels exclude all 280 source components in the earlier E144 DROP run. Two preparation runs reproduced the prompts and separate gold bytes. Publisher-hidden test data stayed closed. Article and pretraining overlap were unquantified. [Source seal](source/stage-v1/source-seal.json) · [Independent preparation](receipts/independent-prep.json)

Both prompts preserve the exact native passage and question, and neither requires an answer marker. Number-only adds 21 prompt tokens per case without changing B8 grouping. Held widths span 102–758 tokens and timing widths span 163–988. All fit within 4K including generation. Each run uses the same original BF16/SDPA reader path, recorded EOS IDs 128001 and 128009, and an independently checked pad fallback. The reported generation-config fingerprint agrees across all seven timing and outcome records. The original generation-config file is outside this archive. [CPU readiness](receipts/local-readiness.json) · [Generation fixture](receipts/trace-fixture.json) · [Timing admission](receipts/timing-admission.json)

HPG job 53725583 completed on one Joel RTX PRO 6000 in 385 scheduler seconds. The measured all-in projection was 827.45 seconds against a 3,000-second admission ceiling. The worst synchronized forced-96/B8 check took 1.874 seconds, and peak allocated memory during admission was 17,241.42 MiB. The audit authenticated all seven outcome file hashes before decoding, reproduced all 28 checkpoint cells and their stop counts, and reproduced the aggregate byte for byte using the independently prepared gold. [Independent completion audit](receipts/completion-audit.json) · [Terminal commitments](receipts/terminal.json)

## Replay

Use Python 3.11 with NumPy and SciPy to verify the package manifest, original source pins, final gate decisions and generated official-scoring fixture.

    python3.11 -B verify_public.py --scorer-fixture

To reconstruct a private inference stage, copy the source directory to an owner-only scratch directory and set aside the packaged source seal for comparison. Use the attested tokenizer and the exact E144 and official DROP source roots. From that scratch copy, run the materializer below. Compare the newly materialized source seal to the packaged reference. The preparation code verifies the prompt token pins, and the Slurm launcher validates the transport manifest before running.

    python3.11 -B materialize.py --prior "$E144" --narrow "$DROP_SOURCE" --tokenizer "$TOKENIZER" --stage stage-v1 --private scorer-private-v1

For an authorized completed private run, the scorer authenticates the outcome and timing hashes before scoring. Run the separately implemented custody and cell audit with the same private inputs. Run the first command from the reconstructed layout and the second from the package root.

    python3.11 -B score_local.py --run "$RUN" --gold "$PRIVATE_GOLD" --tokenizer "$TOKENIZER" --output "$AGGREGATE"
    python3.11 -B source/audit_completed.py --stage "$STAGE" --run "$RUN" --gold "$PRIVATE_GOLD" --tokenizer "$TOKENIZER" --aggregate "$AGGREGATE" --output "$AUDIT"

The public package contains source, counts, scores and hash commitments. Source prompts, references, question identifiers, model weights, individual completions and token trajectories stay in private storage. [Official scorer license](source/stage-v1/ALLENNLP-LICENSE)
