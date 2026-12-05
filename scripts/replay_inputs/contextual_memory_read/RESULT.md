# Do learned outer contexts improve a lexical memory read?

When the right continuation is already in the candidate list, a better reader has room to reduce prediction loss. The previous [equal-candidate experiment](../learned_memory_read/RESULT.md) found that hand-coded low-dimensional score products recovered little of that room. Here each candidate gains a representation of older context while the candidate list, its observed continuations, the local count predictor, and its Bayesian trust law all stay the same.

The new reader compares the 26 bytes at offsets 7 through 32 before the current query to the same offsets before each recorded continuation. Signed positional bigram sketches feed a shared 64-to-16 projection. Identity, signed square, and SiLU transform the projected coordinates before unit normalization and a dot read. The learned score gain starts at zero, making all three predictions identical to the longer lexical comparator at initialization. The comparator adds both 32-byte exact-suffix information and broad outer alignment to the given six-byte score. This is a contextual score-reader comparison on a fixed memory shortlist. It uses ordinary next-byte likelihood and fixed prediction experts.

The three arms have **1,025 parameters** each and train for five passes of 131,072 targets per pass, or **655,360 target exposures** per arm and seed. The scorer trains on the opened Economics and Philosophy datasets. The checkpoint and the longer lexical comparator are selected on the separate, originally opened Sociology and Psychology development data. Hamilton and Madison essays are then held out. Each arm has the same 512 development windows and 1,024 unique scorer-training windows. The 16 Yale Avalon essays form two author panels in the same anthology and genre. Intervals resample essays within each panel and keep all three seeds paired. [Yale Federalist collection](https://avalon.law.yale.edu/subject_menus/fed.asp) · [Protocol](PROTOCOL.md) · [Training receipt](training-source.json) · [Held sources](held-source.json)

| Arm | Hamilton, 62,976 bytes | Madison, 65,536 bytes |
| --- | ---: | ---: |
| Smoothed six-byte lexical | 1.4173487 | 1.3023602 |
| Longer lexical control | **1.4171465** | 1.3015299 |
| Identity contextual reader | 1.4171535 | 1.3014558 |
| Signed-square contextual reader | 1.4171738 | 1.3015489 |
| SiLU contextual reader | 1.4171561 | **1.3014550** |
| SiLU, shuffled outer contexts | 1.4172074 | 1.3015785 |

Losses are nats per byte. SiLU's gain over the stronger longer lexical control is **−0.000010 [−0.000069, +0.000059]** on Hamilton and **+0.000075 [−0.000012, +0.000167]** on Madison. Against the matched identity, the gains are **−0.000003 [−0.000006, +0.000001]** and **+0.000001 [−0.000003, +0.000005]**. The registered advance rule fails in both panels. The stronger lexical control itself improves loss by **0.000202** and **0.000830**, with the Hamilton interval including zero. The learned readers fit a small development gain early and do worse with additional passes. [Held results and intervals](summary.json)

Shuffling only the learned outer-context sketches among far candidate slots, with the longer lexical offset and the continuation bytes fixed, raises loss by **0.000051** and **0.000124**. The candidate and its original short match still exist. The shuffled information is only what the contextual score arm uses. Its perturbation affects the current read and allows future trust to respond to altered evidence. It shows a small causal role for outer-context alignment without establishing a practical gain over the stronger heuristic.

At fixed longer-lexical trust, the hindsight candidate oracle saves **0.210** and **0.220** nats per byte. For the actual SiLU reader, clamping trust to that same fixed path gives immediate gains of **−0.000026** and **+0.000061**, with additional prior-state contributions of **+0.000016** and **+0.000014**. A target-available oracle sees the correct byte. Its difference from the learned score measures immediate ranking opportunity, and does not establish that this representation contains the information to achieve it.

![Development trajectory, paired held contrasts, and centered score geometry](../../../docs/demo/media/contextual-memory-read.png)

## The learned geometry is close to linear

Across the observed held candidate rows, subtracting each row’s mean score removes an offset that has no effect on normalized weights. The resulting score changes from SiLU and identity have a Pearson correlation of **0.996**. The corresponding signed-square correlations with identity and SiLU are about **0.805** and **0.799**. Signed square changes score geometry more strongly. The held loss still offers no evidence that the changed geometry is better. These correlations compare the learned residual to other residuals and exclude the shared lexical offset. They do not treat individual candidates as independent documents.

SiLU returns $x\sigma(x)$, where $\sigma(0)=1/2$ and $\sigma'(x)\le1/4$. Thus $|x\sigma(x)-x/2|\le x^2/4$. For example, the scalar bound at $x=0.2$ is 0.01 around a half-linear output of 0.10. Unit normalization then removes the global factor of one half. On an opened development query sample, the 95th-percentile coordinate magnitude is about **0.19** across the three fitted seeds. This local operating regime helps explain why the fitted scores are so similar. Raising scale up to eightfold after fitting, on development only, produces no consistent improvement; that diagnostic leaves open the effect of training in another operating regime. [Scale diagnostic](activation-preflight.json)

The input sketches cannot see the continuation or any part of the query's future. For a fixed token cutoff, the entire sketch is a deterministic function of the earlier prefix. [Lean](OuterContext.lean) verifies this prefix statement, invariance to replacing a recorded key's value and tail, the positive-gain chord ordering, the zero-gain initialization identity, and the algebraic pieces of the SiLU bound. The scalar mean-value step follows from the logistic derivative and is explained above. Padding and zero projected vectors are handled by clipping in the implementation; the angular interpretation applies to nonzero unit vectors. [Axiom audit](lean-verification.txt)

## Reproduce

Reconstruct the prior [OpenStax](../openstax_bayes_switch/RESULT.md#reproduce), [Gutenberg](../gutenberg_bayes_switch/RESULT.md#reproduce), [court](../conditioned_cache_trust/RESULT.md#reproduce), and [minutes](../learned_memory_read/RESULT.md#reproduce) data. Keep previously downloaded court and minutes sources for paragraph comparisons. Copy the protocol into a clean run directory. Under its `raw/` subdirectory save the 16 Yale sources listed in the held receipt, matching their SHA-256 values. Run with NumPy, SciPy, Torch, bs4, pypdf and Matplotlib installed.

```sh
replays="$PWD/scripts/replay_inputs"
bundle="$replays/contextual_memory_read"
export PYTHONPATH="$PWD:$replays/learned_memory_read:$replays/conditioned_cache_trust:$replays/openstax_bayes_switch:$replays/openstax_recurrent_cache:$replays/gutenberg_bayes_switch"
export OPENBLAS_NUM_THREADS=1
python "$bundle/context_tape.py" "$run" "$original_openstax" "$new_openstax"
python "$bundle/prepare_essays.py" "$run" "$original_openstax" "$new_openstax" "$gutenberg" "$court" "$minutes"
for seed in 881431 881449 881461; do
  python "$bundle/context_experiment.py" fit "$run" "$original_openstax" "$new_openstax/fit-seal.json" "$minutes" --seed "$seed"
done
python "$bundle/context_experiment.py" seal "$run" "$original_openstax" "$new_openstax/fit-seal.json" "$minutes"
for seed in 881431 881449 881461; do
  python "$bundle/context_experiment.py" score "$run" "$original_openstax" "$new_openstax/fit-seal.json" "$minutes" --seed "$seed"
done
python "$bundle/context_experiment.py" summary "$run" "$original_openstax" "$new_openstax/fit-seal.json" "$minutes"
python "$bundle/activation-preflight.py" "$run" "$original_openstax" "$new_openstax/fit-seal.json" "$run/activation-preflight.json"
python "$bundle/plot_context.py" "$run" /tmp/contextual-memory-read.png
```

The held tapes have zero exact window matches across all earlier prepared panels and across these two author panels. The source and training receipts trace **1,879,425** training/development and **1,210,191** held candidate positions back to the original chapters and essays. The held prefix reference performed 160 brute-force and future-edit fixtures. Whole-reader parameter derivatives match independent Torch autodiff within 6e-17 in the fixture. An independent CPU fit and scoring run reproduced all nine selected checkpoint digests, sealed fit receipts, per-seed scores, and summary byte for byte. No GPU reservations were needed.
