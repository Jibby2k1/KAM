# Retaining record identity helps the read more than the adapter learns

We started three equal-capacity adaptations from the same pinned DistilGPT-2. One objective uses the previous matching record's continuation. A second draws from the same old successor distribution independently of what the previous record predicted. The third trains only the local prediction. Each uses the same 36,864 trainable rank-eight parameters, paired seeds, and 524,288 target exposures. Frozen cache weights and fixed memory gates are shared. The zero-output initialization reproduces the unadapted model's logits exactly. All fitted decoders are then tested with every read. [Registered protocol](PROTOCOL.md) · [Initialization fixture](initialization-fixture.json)

## Held transfer

| Held cohort | Scored subwords | Frozen initial retained PPL | Adapted retained PPL | Training + read gain vs. independent | Training-only gain at the same read | Read gain on the frozen initial model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UK 2025 MPC minutes | 12,288 | 37.533 | 38.184 | 0.015495 [0.010895, 0.019756] | 0.000182 [0.000137, 0.000234] | 0.015259 [0.010864, 0.019318] |
| Pooled nonfiction | 33,088 | 40.574 | 41.490 | 0.003291 [0.002639, 0.003955] | 0.000149 [0.000127, 0.000171] | 0.002751 [0.002162, 0.003356] |
| Van Loon | 20,992 | 44.135 | 45.206 | 0.002820 [0.002176, 0.003515] | 0.000158 [0.000131, 0.000185] | 0.002305 [0.001741, 0.002930] |
| Washington | 12,096 | 35.064 | 35.750 | 0.004110 [0.002774, 0.005523] | 0.000133 [0.000094, 0.000171] | 0.003524 [0.002240, 0.004885] |

Gains are paired reductions in nats per subword. Intervals resample meetings or contiguous 4,096-token blocks, stratified by title and keeping the three paired seed differences together. PPL exponentiates the mean seed NLL. The architecture-training criterion fails in both cohorts because improvement under the same read is below **0.001**. Replacing only the trained retained read with independence raises loss by **0.01532** and **0.00315**. That intervention holds both candidate marginals, the decoder, the posterior gate and the fresh lookup fixed. [Full crossing and uncertainty](summary.json)

All three adaptation objectives worsened transfer at the same retained read relative to frozen initialization. The retained-objective adaptation raises NLL by **0.01721 [0.00982, 0.02381]** on UK minutes and **0.02231 [0.01896, 0.02574]** on nonfiction. Meanwhile the selected retained fits lower development NLL by about **0.025** on the fixed OpenStax selection text. The frozen retained read is the strongest measured same-read reference in both fresh cohorts. Thus the combined gains in the table establish useful record identity, with a much smaller contribution from training and an absolute transfer regression at the selected training dose.

The held 45,376 subwords come from eight regular Bank of England 2025 minutes and the project-unused nonfiction books *The Story of Mankind* and *Up From Slavery*. The minutes use the official body in document order, starting at the minutes heading. The books use contiguous narrative passages. No held 129-token window duplicates original training/development input or the earlier project evaluation tapes. The frozen model may have seen the old books during its original pretraining. The official 2025 minutes postdate the pinned base checkpoint. [Source audit](held-source.json) · [Bank of England schedule](https://www.bankofengland.co.uk/news/2024/september/monetary-policy-committee-dates-for-2025) · [Van Loon](https://www.gutenberg.org/ebooks/754) · [Washington](https://www.gutenberg.org/ebooks/2376)

![Development trajectories, effective adapter cosine, and held training/read separation](../../../docs/demo/media/common-pretrained-identity.png)

## What the adapted decoder actually changes

Use the retained inference rule with one adapted decoder's current token probabilities and the other's previous token probabilities. The current swap accounts for **0.000179** and **0.000145** of the small training-specific contrast. The previous swap contributes **0.000003** and **0.000004**. This computation averages intervention orders, preserves the record distribution and local timing, and isolates where the learned decoder differences enter the frozen inference computation.

The two memory-trained output maps also end with similar measured directions. At the final saved age, their cosine is **0.99959–0.99991** across the nine paired seed-by-layer comparisons, measured on the entire effective matrix. All six checkpoints include the singular values. Despite the nominal rank-eight capacity, the largest singular value accounts for more than **96%** of the squared effective weight in every final retained adapter. These are properties of these fitted residual maps and their sampled training trajectories.

For a rank-eight adapter with factors $B$ and $A$, the output edit is $BA$. Changing latent coordinates by replacing the factors with $BG$ and $G^{-1}A$ leaves that map exactly the same. We compare effective maps, not factors that depend on this choice of coordinates. Lean checks the rank bound, zero initial write, coordinate invariance, and a trace identity that computes the full effective-map inner product in eight dimensions. [Lean proof](AdapterGeometry.lean) · [Axiom audit](lean-verification.txt)

## Which residual maps caused the transfer regression?

A secondary intervention uses the already-scored sources and turns each of the three learned output maps off and on. Turning all three off restores the frozen predictions exactly. Turning all three on reproduces the selected retained predictions exactly. Averaging each block's effect across all orders assigns the largest share of the transfer regression to block 3. Contributions below are increases in held NLL in nats per subword.

| Enabled block contribution | UK minutes | Pooled nonfiction |
| --- | ---: | ---: |
| 3 | +0.01031 [0.00566, 0.01438] | +0.01065 [0.00865, 0.01280] |
| 4 | +0.00607 [0.00395, 0.00827] | +0.00569 [0.00479, 0.00660] |
| 5 | +0.00084 [−0.00141, 0.00277] | +0.00597 [0.00493, 0.00700] |

Block 5 alone **helps** the UK minutes by 0.00225. Removing it from the full adapted model also helps the minutes, by 0.00415. The same learned map can therefore help or hurt depending on which other edits are active. Replacing any one retained-trained map with its independently trained counterpart at equal Frobenius norm changes either cohort's loss by less than **0.00010** in mean. The measured regression is common to these closely aligned adaptations, with an interaction among the fitted output maps. This intervention uses opened held data and does not change the registered training decision. [Physical intervention design](LAYER_AUDIT.md) · [All eight subsets and norm-matched controls](layer-summary.json) · [HPG receipts](layer-job-receipt.txt) · [Interactive toggle](https://www.raulv.dev/KAM/research-archive.html#common-pretrained-identity)

## Replay

Use the original GPT-2 tokenizer and the OpenStax train and development tapes from the [joint training experiment](../retained_joint/RESULT.md). Take the raw UK minutes URLs and Gutenberg file IDs from the held-source receipt. Put the official month HTML files and the numeric book text files under the new run's raw directory. Copy the protocol and inherited fit-source receipt. Put the pinned DistilGPT-2 files under the run's model directory. Fit and held jobs ran separately on non-Bala HiPerGator L4s, with held scoring after all three fit seals. [Slurm receipts](job-receipt.txt)

From this script directory:

```sh
export PYTHONPATH=../gate_factorial:../retained_cross:../retained_joint:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross
python adapter_fixture.py "$run"
python prepare_held.py "$run" "$tokenizer" "$original_openstax" "$additional_openstax" "$joint" "$cross" "$gate" "$adaptive" "$occurrence" "$experts" "$span" "$modern"
for seed in 881431 881449 881461; do
  python adapt.py fit "$run" --seed "$seed" --device cuda
done
for seed in 881431 881449 881461; do
  python adapt.py held "$run" --seed "$seed" --device cuda
done
python summarize.py "$run"
python plot_common.py "$run" "$run/common-pretrained-identity.png"
```

To reproduce the secondary layers, run `python layer_audit.py "$run" --seed "$seed" --device cuda` for each of the three seeds after the primary held scoring, then run `python summarize_layers.py "$run"`. CPU replay repeats both aggregate files byte for byte from the verified capture arrays and fitted checkpoints. [CPU replay](cpu-replay.txt)
