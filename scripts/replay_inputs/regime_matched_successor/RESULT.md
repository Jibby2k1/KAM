# Can a short matched-context scorer learn?

The frozen full-context scorer passed on both fresh panels. It improved next-token likelihood over the lexical fit on 2024 ECB accounts and the two books pooled. Keller supplies 94% of the pooled book gain. The directly trained six-token scorer and the agreement penalty both fell short in commissioning.

Directly training on six-token query and record pairs recovered some of the value of context on previously opened textbook chapters. The full specialist learned more, and only it passed the declared transfer gate. Penalizing disagreement made the two lengths assign much more similar record probabilities and reduced the average predictive gain.

## A matched fit with the cache and language model frozen

The six arms have the same ten score coefficients, paired minibatches, optimizer, and ordinary prediction probabilities. The lexical control uses seven shared prefix features and three zero columns. Full and short specialists use frozen DistilGPT-2 contextual cosines at layers 2, 4 and 6. The short views keep the last six tokens of both 32-position landmarks. The shared models reuse one parameter vector across both views. The agreement arm adds 0.10 times half-symmetric KL on the conditional record probabilities. The product arm uses the dot products of the query and record displacement vectors from the crossed context edit instead of the raw cosines. All arms begin from the original read. They share a bounded residual, a fixed compatible record list and gate, and exact unchanged outcomes when the correct token falls outside any altered branch. [Protocol](PROTOCOL.md) · [Capture receipt](input-receipt.json)

We cross-fitted on five disjoint folds from 46 OpenStax chapters and scored a separate fit on already opened 2025 UK minutes and two nonfiction books. The matched training path has 240 steps per seed and fold and 30,340 eligible-event exposures per all-chapter fit, each scored in two views. The 74,816 target subwords include all positions with unchanged read scores. Results pair the three seeds and resample intact chapters, meetings or book blocks by title. [Exact fit seals](fit-lock.json) · [Full opened results](results.json)

| Opened cohort | Full over lexical | Six-token over lexical | Six-token over full |
| --- | ---: | ---: | ---: |
| OpenStax | +0.000497 [+0.000268, +0.000735] | +0.000200 [−0.000002, +0.000406] | −0.000297 [−0.000527, −0.000075] |
| UK minutes | +0.000447 [+0.000263, +0.000614] | +0.000157 [−0.000113, +0.000425] | −0.000289 [−0.000542, −0.000031] |
| Pooled books | +0.000010 [−0.000126, +0.000145] | −0.000190 [−0.000384, −0.000012] | −0.000200 [−0.000398, −0.000013] |

Effects are NLL gains in nats per subword. On the textbooks, mean perplexity across seeds is **24.17433** with the lexical fit, **24.16949** with the short fit, and **24.16231** with the full fit. On the ambiguous queries where the correct successor is available, accuracy is **61.75%**, **62.20%**, and **65.65%**, respectively. At fixed weights the contextual score assignment matters. The short fit gains **0.000823 [0.000333, 0.001379]** over a within-list permutation on textbooks, while the full fit gains **0.001484 [0.000773, 0.002323]**. The displacement product gains **0.000274** over lexical on textbooks, with an unresolved negative point estimate on UK minutes and pooled books. The registered gate requires more than usefulness on the textbook subset. [Opened grouped scores](results.json)

## Frozen transfer to the ECB and fresh books

All six final score vectors per seed were locked before capturing fresh features or predictions. The 47,616 subwords span eight [European Central Bank monetary policy accounts](https://www.ecb.europa.eu/press/accounts/html/index.en.html), 24 blocks from Du Bois's [The Souls of Black Folk](https://www.gutenberg.org/ebooks/408), and 45 blocks from the Gutenberg edition of Keller's [The Story of My Life](https://www.gutenberg.org/ebooks/2397). The causal tape verified 257,117 stored successors and 308 brute-prefix and future-edit probes. The source screen found zero exact 129-token overlaps against the screened roles. [Source roster and receipt](transfer/roster.json) · [Frozen test rule](transfer/PROTOCOL.md) · [Fit lock](transfer/fit-lock.json)

| Fresh source | Targets | Lexical PPL | Full PPL | Six-token PPL | Full gain over lexical, nats/subword |
| --- | ---: | ---: | ---: | ---: | ---: |
| ECB accounts | 12,288 | 33.16184 | 33.14504 | 33.16107 | +0.000507 [0.000328, 0.000680] |
| Du Bois | 12,288 | 68.92569 | 68.91777 | 68.93147 | +0.000115 [−0.000108, +0.000326] |
| Keller | 23,040 | 45.25331 | 45.21196 | 45.23839 | +0.000914 [0.000481, 0.001418] |
| Pooled books | 35,328 | — | — | — | +0.000636 [0.000347, 0.000972] |

Perplexity is the mean of the three seed-specific perplexities. Both primary panels exceed the prespecified +0.00025 gain, with positive seed-level gains against the lexical fit and the cyclic context reassignment. The gains over reassignment are **+0.001476 [0.000966, 0.002124]** on ECB accounts and **+0.001361 [0.000680, 0.002267]** on the pooled books. The ECB mean is positive in all eight meetings. The Keller effect remains above +0.00076 after removing any one book block. The Du Bois interval is unresolved and the Keller-heavy mixture limits the pooled claim. Absolute gains on ordinary text are small. Only **408 of 12,288** ECB targets and **574 of 35,328** book targets have the correct successor among competing compatible records. On those eligible rows the gain averages **0.01527** and **0.03915** nats per target, respectively. The experiment compares cache score maps with an unchanged decoder, and its assignment sham probes which record receives a contextual score. The previous older-text replacement test addresses the different question of whether the original older words are required. [Fresh outcomes](transfer/results.json) · [Source contribution audit](transfer/source-audit.json) · [Course plot](https://www.raulv.dev/KAM/research-archive.html#regime-matched-successor)

## Agreement and accuracy measure different properties

For positive record probabilities $p_i$ and $q_i$, the half-symmetric KL is

$$\frac12\sum_i (p_i-q_i)(\log p_i-\log q_i).$$

Each term is nonnegative because the logarithm preserves order. Lean checks term nonnegativity, the zero condition, finite-sum nonnegativity, and factorization of each record’s log ratio into its successor and within-successor terms. Equal record distributions can still allocate little probability to the correct label. Empirically, the penalty reduces development disagreement from **0.14441 to 0.00677 nats per ambiguous read**, but costs **0.000236 [0.000087, 0.000387] nats/subword** against the same shared scorer trained without the penalty, averaging both context lengths. Grouping duplicate records by their emitted successor attributes about **84%** of the unpenalized disagreement to changes in successor probabilities. The penalty lowers that component from **0.12041 to 0.00571**. Changes in the relative weights of duplicate records account for the rest. This narrows the explanation for the failed objective at the registered penalty weight. [Lean proof and axiom audit](RegimeAgreement.lean) · [Successor decomposition](agreement-audit.json)

## Reproduce the fit and transfer

Reconstruct the model, opened and fresh score-tape ancestors from the [contextual study](../contextual_successor/RESULT.md) and [prior score crossing](../conditional_successor/RESULT.md). Include the parent contextual package, its fresh and history-dose subdirectories, and the earlier replay dependencies on the Python module path. Use distinct run directories for this opened comparison and its transfer. The capture wrappers depend on the same pinned DistilGPT-2 and the supplied environment in the parent study. Use the frozen roster URLs and manifest filenames to obtain transfer raw documents.

```bash
export PYTHONPATH=".:../contextual_successor:../contextual_successor/fresh:../contextual_successor/history_dose:../conditional_successor:../gate_factorial:../common_pretrained_identity:../retained_joint:../retained_cross:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python prepare_regimes.py "$context_run" "$regime_run"
python train_regimes.py "$prior_root" "$context_run" "$regime_run" "$regime_run/results.json"
python agreement_audit.py "$prior_root" "$context_run" "$regime_run" "$regime_run/agreement-audit.json"
python transfer/prepare_transfer.py "$prior_root" "$context_run" "$regime_run" "$transfer_run"
python transfer/score_transfer.py "$prior_root" "$context_run" "$regime_run" "$transfer_run" "$transfer_run/results.json"
python transfer/source_audit.py "$transfer_run/results.json" "$transfer_run/source-audit.json"
python plot_regimes.py "$regime_run/results.json" regime-learning.png --transfer "$transfer_run/results.json"
```

Use `regimes.sbatch` after regime preparation and `transfer/transfer.sbatch` after transfer preparation to materialize each capture before its scoring command. Copy the locked protocol files and capture helpers to each run directory before submission. The fit lock and opened output regenerate byte for byte on CPU. The transfer results also replay exactly. All seven feature capture tasks ran on L4s outside Bala. [Opened job receipt](job-receipt.txt) · [Opened CPU replay](cpu-replay.txt) · [Fresh job receipt](transfer/job-receipt.txt) · [Fresh CPU replay](transfer/cpu-replay.txt)
