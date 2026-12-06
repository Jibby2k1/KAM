# Does a contrastive objective help a pretrained model use memory?

Development selected the frozen starting point in all three seeds. The forced-final contrastive checkpoints changed held perplexity by less than 0.02 on either cohort and missed the registered gain. With the retained read fixed, training on either ordinary likelihood objective helped the Bank of England minutes and hurt the pooled book cohort. The frozen read itself still benefited from preserving the identity of a record.

## A controlled comparison on ordinary text

All three arms start from pinned DistilGPT-2 and use the same 36,864 trainable attention-output adapter parameters, fixed retrieval scores and gates, full-vocabulary KL anchor, and 524,288 training targets per seed. Each score uses the same retained read at inference. The independent training read preserves both token marginals but breaks the link between tokens from the same record. Selection uses 29,440 development subwords. All three fit seals were locked before scoring 12,288 subwords from eight [2024 Bank of England meetings](https://www.bankofengland.co.uk/news/2023/september/mpc-confirmed-dates-for-2024) and 19,648 subwords from 39 intact blocks of [The Prince](https://www.gutenberg.org/ebooks/1232) and [Beyond Good and Evil](https://www.gutenberg.org/ebooks/4363). The causal fixture audited 161,444 stored successors and 188 brute-prefix and future-edit checks. The source audit found zero exact window overlap under the registered checks. [Frozen protocol](PROTOCOL.md) · [Source receipt](held-source.json)

| Training objective | Selected updates in each seed | Minutes PPL, retained read | Books PPL, retained read | Minutes PPL, plain | Books PPL, plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen decoder | 0 | 33.5269 | 64.6115 | 39.7799 | 66.7291 |
| Signed contrast + KL, selected | 0 | 33.5269 | 64.6115 | 39.7799 | 66.7291 |
| Signed contrast + KL, forced final | 1,024 | 33.5278 | 64.6017 | 39.7810 | 66.7191 |
| Retained NLL + KL | 1,024 | 33.2678 | 64.7631 | 39.4424 | 66.9290 |
| Independent NLL + KL | 1,024 | 33.2669 | 64.7672 | 39.4416 | 66.9327 |

Positive paired NLL gains favor training. The forced-final signed fit gains **−0.000026 [−0.000099, +0.000047]** on the minutes and **+0.000152 [+0.000079, +0.000232]** on the books, in nats per subword. The selected signed fit gains exactly zero against the frozen initialization. The retained and independent proper objectives gain **+0.007760** and **+0.007785** on the minutes, and **−0.002344** and **−0.002408** on the books. Paired 95% intervals resample intact meetings or book blocks, stratified by title for the pooled books. The two books and eight meetings delimit the source-level generalization of this experiment. [Held summaries and seed intervals](summary.json)

## Why the difference is hard to train

For the observed next token, write the retained and independent probabilities as $p_R$ and $p_I$. Their loss difference is

$$L_R-L_I=-\log p_R+\log p_I=\log(p_I/p_R).$$

Changing $(p_R,p_I)$ from $(0.5,0.5)$ to $(0.4,0.2)$ improves this ratio objective even though the retained predictor gives the observed token a lower probability. Lean checks the identity, cancellation of the common term, and this counterexample. The full-vocabulary KL separately penalizes drift in the plain decoder. On development the final contrast checkpoints raised the retained-versus-independent gap by 0.000014–0.000016 nats/subword while raising absolute retained NLL by 0.000224–0.000313. The corresponding gap increments on the two held cohorts were just 0.000010 and 0.000003 nats/subword. The frozen decoder's own paired read gaps were **0.017200** and **0.003759**. [Lean proof](ContrastObjective.lean) · [Compiler and axiom audit](lean-verification.txt)

A separate full-dimensional audit differentiated both read losses on 46 opened development documents, with 5,888 next tokens at each seed and checkpoint. Across three seeds and checkpoints 0, 128 and 1,024 of the earlier retained-likelihood fit, the norm of the gradient difference was **4.63–5.07%** of the independent gradient norm. The cosine between the two full gradients was **0.99873–0.99897**. This quantifies how much of the shared training direction disappears when taking the difference. The gradient audit uses the earlier fit, so it does not measure the contrast arm's own trajectory. [Gradient design](GRADIENT_AUDIT.md) · [Gradient norms and directions](gradient-summary.json) · [Training and gradient figure](https://www.raulv.dev/KAM/research-archive.html#contrastive-memory-adaptation)

## Replay

Reuse the model and fit tapes from the [common pretrained adapter protocol](../common_pretrained_identity/RESULT.md). Copy the registered protocol and inherited fit-source receipt into a new run directory. Put the raw HTML and numeric book files under its raw directory using the held-source receipt. Materialize the two prior runs as sibling directories named `common-pretrained-identity` and `retained-joint`. Source preparation also takes the prior held-run directories named in the source receipt, with their tapes. Their complete manifests are checked before the new tape is written.

```sh
export PYTHONPATH=../common_pretrained_identity:../retained_cross:../retained_joint:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross
python train_contrast.py fixture "$run"
python prepare_contrast.py "$run" "$tokenizer" "$original_openstax" "$additional_openstax" "${prior_held_runs[@]}"
for seed in 881431 881449 881461; do
  python train_contrast.py fit "$run" --seed "$seed" --device cuda
done
for seed in 881431 881449 881461; do
  python train_contrast.py held "$run" --seed "$seed" --device cuda
done
python summarize_contrast.py "$run"
```

For the gradient audit, apply `gradient_audit.py` to the earlier `common-pretrained-identity` run at each seed. Copy its per-seed `gradient-audit.json` to the new run as `gradient-<seed>.json`. Then run `python summarize_gradients.py "$run" "$prior_common"` and `python plot_contrast.py "$run" "$run/contrastive-adaptation.png"`. Both aggregate summaries replayed byte for byte. All nine jobs finished on HiPerGator L4s outside Bala. [CPU replay](cpu-replay.txt) · [Fit and held jobs](job-receipt.txt) · [Audit jobs](gradient-job-receipt.txt)
