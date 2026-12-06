# Keeping a retrieval record across two tokens

A frozen language model predicts a token with help from a cache of recent text. The original cache makes a fresh lookup at every step. Here it also keeps the preceding lookup for one more token. After observing the first token, the model keeps only the old records that predicted it and uses their stored continuations as a small extra vote. This changes what memory carries forward while keeping the underlying decoder, candidate lists, and fixed one-token cache. One scalar per arm is chosen on 37,568 previously opened OpenStax development tokens. [Protocol](PROTOCOL.md) · [Fit seal](fit-seal.json) · [Fixed cache comparison](../subword_expert_cross/RESULT.md)

## Held prediction on three books

| Book | Scored GPT-2 subwords / chapters | Fresh-cache perplexity | Retained-record perplexity | Gain over fresh cache | Gain over tuned independent coupling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wilde, *The Picture of Dorian Gray* | 15,360 / 20 | 34.647 | 34.261 | 0.01119 [0.00708, 0.01577] | 0.00562 [0.00346, 0.00795] |
| Stoker, *Dracula* | 20,736 / 27 | 50.455 | 49.913 | 0.01079 [0.00744, 0.01462] | 0.00665 [0.00482, 0.00867] |
| Dana, *Two Years Before the Mast* | 27,648 / 36 | 54.616 | 54.096 | 0.00956 [0.00630, 0.01293] | 0.00469 [0.00285, 0.00654] |

Gains are reductions in nats per subword. Paired 95% intervals resample chapters within each book. All three exceed the prespecified gains of 0.001 over the freshly read cache and 0.0005 over separately calibrated independent coupling, with all six lower bounds positive. The same-gate independent control preserves both token marginals and loses 0.00390–0.00597 nats per subword relative to retaining the record. Keeping the record with a constant gate loses 0.00514–0.00581 relative to the posterior-scaled gate. A disjoint-pair schedule gives gains of 0.00469–0.00580 over the fresh cache. All extended arms exactly reproduce the fresh cache when the first observation has no support or falls outside the within-window schedule. These books are new to the project. They may have appeared in the original frozen model's pretraining. [Full contrasts](summary.json) · [Source and overlap checks](source-receipt.json) · [Wilde](https://www.gutenberg.org/ebooks/174) · [Stoker](https://www.gutenberg.org/ebooks/345) · [Dana](https://www.gutenberg.org/ebooks/4277)

![Held loss contrasts on all tokens and supported tokens, with distributions of posterior cache trust](../../../docs/demo/media/subword-span-filter.png)

An unchanged replication on all 16 regular 2024–2025 FOMC minutes also passed. The retained records improve on the fresh cache by **0.05000** and **0.03833** nats per subword in the two year panels. [Post-checkpoint transfer and controls](modern/RESULT.md)

## What the extra state represents

Let record $j$ have normalized weight $w_j$ and successive stored tokens $(x_j,y_j)$. The earlier lookup assigns joint mass $J(a,b)=\sum_j w_j\mathbf{1}[x_j=a,y_j=b]$, with first marginal $C_1(a)=\sum_jw_j\mathbf{1}[x_j=a]$. If the frozen mixture assigns $B_t(a)$ to the observed token $a$, the posterior probability it came from the cache is $p=gC_1(a)/B_t(a)$, where $g$ is the baseline cache fraction. The next prediction mixes the fresh proposal with $J(a,b)/C_1(a)$ at weight $\alpha p$. The fitted $\alpha$ is 0.316. The earlier posterior always uses the original proposal, so the rule never feeds the newly mixed probability back into itself.

For example, suppose the old records are **red bird**, **red boat**, and **blue ship**, with weights 0.5, 0.2, and 0.3. Seeing **red** leaves mass 0.7. Within those surviving records the next-token probabilities become $5/7$ for **bird** and $2/7$ for **boat**. Independent coupling replaces $J$ by $C_1C_2$. It preserves both marginal histograms, and after **red** still assigns 0.3 to **ship**. The distinction is the pairing of the two values within a record. [Interactive example](https://www.raulv.dev/KAM/research-archive.html#retained-record-span)

Conditioning on the first token projects the normalized record weights onto the simplex face supported by matching records. The KL divergence from the conditional weights to the old weights equals $-\log C_1(a)$. Its mean is 1.13–1.32 nats on supported rows across books, even though the auxiliary branch gets about 1% average mixture mass over all targets. When the correct successor is present only in a record that fails the first match, retaining the record raises loss versus the fresh cache by 0.0502–0.0605 nats per subword on those rows. This subgroup uses the observed target to diagnose a failure mode. The gate itself only uses the preceding observed token. [State and subgroup measurements](summary.json)

Nearest-neighbor language modeling gives a reference for one-token interpolation. RETRO gives a different design that cross-attends to retrieved chunks. This experiment isolates one transition within a fixed cache. It measures held inference likelihood with a frozen decoder and one calibrated scalar per arm. Matched neural pretraining and transfer across decoder backbones remain open. [Nearest-neighbor language modeling](https://arxiv.org/abs/1911.00172) · [RETRO](https://arxiv.org/abs/2112.04426)

## Reproduction and checks

The capture audit verifies all **355,109** held successor positions against source indices. The successor precedes the original query by at least seven subwords. The original tape builder also checks 332 held windows against brute causal-prefix fixtures. HPG job **54366074** made frozen DistilGPT-2 predictions in 32 seconds on one UF DSI L4. CPU replay reproduces the fit seal and held summary byte for byte using those frozen predictions. Lean checks normalized posterior mass, posterior bounds, joint factorization, both independent margins, invariance to splitting the mass of a record, and the sign of a conditional improvement. The axiom audit contains the standard axioms only. [Job receipt](hpg-job-receipt.txt) · [Lean proof](RetainedRecord.lean) · [Axiom audit](lean-verification.txt)

Use the pinned tokenizer, weights and original prepared inputs from the [occurrence](../subword_occurrence_write/RESULT.md) and [crossed-expert](../subword_expert_cross/RESULT.md) studies. Fetch the three Gutenberg sources listed above into a fresh work directory's `raw/` as `174.txt`, `345.txt`, and `4277.txt`. The capture verifies their exact digests. Running from this script directory, set `PYTHONPATH=../subword_occurrence_write:../subword_expert_cross`, then run:

```sh
python capture_span.py "$work" "$occurrence" "$cross" "$original_openstax" "$additional_openstax" "$prior_gutenberg_raw"
python filter.py calibrate "$work" "$occurrence"
for book in wilde stoker dana; do
  python frozen_span_lm.py "$work" "$book" --device cuda --threads 2
done
python filter.py score "$work" "$occurrence"
python plot_span.py "$work" "$work/subword-span-filter.png"
```

The frozen evaluator expects the pinned DistilGPT-2 files in `$work/model`. All derived result and prediction receipts include hashes. The scoring directory is write-once per stage.
