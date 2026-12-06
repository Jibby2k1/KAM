# Does the capacity gain survive transcript formatting?

## The words and scored targets stay fixed

Each of four transcript versions preserves the same spoken words, punctuation, speaker labels and character offsets. The raw version keeps the published line breaks. The flat version replaces every line break with one space. Two equal-dose controls remove the same number of breaks either beside speaker headings or between prose paragraphs. Changing separators can retokenize the model inputs. To avoid comparing different targets, we score only speech tokens with the same token ID and nonwhitespace span in every version. Every selected token has exactly 128 preceding tokens in each backbone input and its previous-token posterior is scored from the same forward pass. The original twelve candidate slots are an exact prefix of the registered 24-slot bank in every format.

The sources are the [eight 2025 conferences](https://www.rba.gov.au/monetary-policy/media-conferences/2025/) used in the earlier attribution and the [seven 2026 conferences](https://www.rba.gov.au/monetary-policy/media-conferences/2026/) through November, held for this comparison. Neither backbone is updated. The primary contrast keeps the retained list at twelve and widens the current list to twenty-four. [Protocol](PROTOCOL.md) · [Roster](roster.json) · [Preparation receipt](source-receipt.json)

## The capacity gain survives flattening on fresh speech

Both checkpoints pass the prespecified rule on 7,316 common speech targets across seven held conferences. The table reports reductions in negative log likelihood from widening the current list, in nats per aligned subword. The bootstrap resamples whole conferences. A practical pass requires a point gain of at least 0.001 and a lower 95% bound above zero.

| Format | DistilGPT-2 gain [95% CI] | GPT-Neo gain [95% CI] |
| --- | ---: | ---: |
| Published breaks | 0.007892 [0.002910, 0.014885] | 0.003897 [0.001354, 0.006259] |
| Flattened | 0.007522 [0.002378, 0.014741] | 0.003403 [0.001185, 0.005622] |
| Speaker-adjacent breaks removed | 0.007929 [0.002942, 0.014925] | 0.003896 [0.001367, 0.006270] |
| Within-turn breaks removed | 0.007890 [0.002910, 0.014851] | 0.003902 [0.001361, 0.006263] |

On the flattened targets, perplexity is 54.7106 with the local DistilGPT-2 predictor, 52.9498 with the 12/12 read and 52.5530 with the 24/12 read. For GPT-Neo the corresponding values are 36.4358, 35.3631 and 35.2429. These are selected-speech perplexities within 128-token windows. Flat-minus-raw gain is −0.000371 [−0.000912, +0.000065] for DistilGPT-2 and −0.000493 [−0.001299, +0.000121] for GPT-Neo. The intervals for the matched speaker-adjacent versus within-turn effects also span zero. A gain survives removing the line breaks. The size of the difference between renders remains uncertain.

Widening the current list increases correct-token reach from 1,810 to 2,029 of the 7,316 flattened targets. Newly reached targets account for +0.010166 nats/subword of Distil's average gain and +0.005861 of Neo's. Existing hits that get worse contribute −0.003274 and −0.003087. Increasing both widths yields less log-loss gain than summing the two isolated changes on each fresh flattened model. The flat replay on eight already opened 2025 conferences has positive means of 0.005547 and 0.002512 on 7,302 comparable targets. This study isolates a fixed lexical read under a rendering change in one institutional family. A learned mechanism and a gain from pretraining require separate tests. [Aggregate and per-conference results](results.json) · [Candidate-support audit](support-audit.json) · [Figure](../../../docs/demo/media/transcript-format.png)

## Why extra records can help or hurt

Let the old shortlist have total prior weight $W$ and correct-token proportion $q$. Let the appended records have weight $D$ and correct-token proportion $r$. The change in the cache's probability for the correct token is

$$\frac{Wq+Dr}{W+D}-q=\frac{D}{W+D}(r-q).$$

If an old list gives the correct token three quarters of its weight and the added list gives it one quarter, equal pool weights move the combined proportion to one half. If the added list gives the token nine tenths of its weight, the combined proportion rises to 0.825. With positive added mass, the append improves the correct-token probability exactly when the added pool has the higher correct-token fraction. Lean checks both statements. The actual model further mixes this current-token change with the frozen local predictor and the fixed retained read. [Lean proof](AppendMass.lean) · [Verification](lean-verification.txt)

## What a width selector would need to learn

On the earlier opened capacity panels, even the best hindsight choice of one constant blend weight per backbone and cohort improves the wide read by at most 0.000031 nats/subword. A Bayesian mixture that resets to equal prior weights for each transcript or book block and updates only on previously scored tokens loses 0.000188 to 0.000451 nats/subword compared with fixed width 24. Choosing the better width separately for each target in hindsight would improve by 0.00199 to 0.00375. This gap motivates a prefix-visible selector trained to tell when added records help. The per-target oracle uses the true next token, so it provides headroom rather than a deployable result.

For a constant blend $p_a=p_{12}+a(p_{24}-p_{12})$ with positive endpoint probabilities, each target contributes the negative-log slope $-(p_{24}-p_{12})/p_a$. Lean verifies that the slope is increasing, so the sum can be minimized by bisection with endpoint checks. The prequential replay independently checks that the product of one-step mixture predictions equals the marginal sequence likelihood. [Constant blend](mixture-audit.json) · [Online mixture](online-audit.json) · [Lean proof and audit](CapacityMixture.lean) ([compiler output](mixture-lean-verification.txt))

A two-outcome example shows why the near-zero gain from a constant blend is empirical. Take two forecasts assigning opposite probabilities $p$ and $1-p$ to the same binary event, and observe one instance of each outcome. Each forecast assigns product likelihood $p(1-p)$. Their equal mixture assigns $1/4$, improving by $(p-1/2)^2$. Lean checks the strict improvement for $p$ away from $1/2$ and proves that the retained prediction cancels when taking the difference between blend endpoints. [Worked example in Lean](WidthAgreement.lean) · [Axiom audit](width-agreement-lean-verification.txt)

## Replay

Reconstruct the pinned DistilGPT-2 and GPT-Neo checkpoints and inherited source roles from the [capacity study](../fresh_scale_capacity/RESULT.md) and [backbone crossing](../contextual_portability/RESULT.md). Add both replay packages, the contextual history-dose directory and the earlier modules to the Python import path. Put the raw pages from the frozen roster under the run's raw directory, using each date as its filename. Keep the protocol and manifest hashes constant. Run these commands from the transcript_format directory in the inherited Python environment. The CPU replay used NumPy 2.4.6, Beautiful Soup 4.15.0, tokenizers 0.22.2, PyTorch 2.10.0 and Transformers 4.57.3. Capture both backbones on the same registered tape before running the scoring command.

```bash
export PYTHONPATH="../fresh_scale_capacity:../contextual_portability:../regime_matched_successor/transfer:../regime_matched_successor:../contextual_successor:../contextual_successor/fresh:../contextual_successor/history_dose:../conditional_successor:../gate_factorial:../common_pretrained_identity:../retained_joint:../retained_cross:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python prepare_pairs.py "$prior_root" "$capacity_run" "$port_run" "$run"
python score_pairs.py "$run" "$run/results.json"
```

Submit `format_pairs.sbatch` for array indices 0–4 between the two commands, with the run and both pinned model directories as arguments. [HiPerGator receipts](job-receipt.txt) · [CPU replay](cpu-replay.txt)
