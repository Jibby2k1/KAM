# What does a fixed-memory KAM adapter read from its support bank?

Fixed-memory KAM improved 8K GovReport perplexity by 0.638% relative to matched dot and lost 1.19% on complete WikiText. The fixed adapter computes a query from each current hidden state, selects four of its fixed randomly initialized support keys, and blends learned value vectors. The dot residual directly attends to prior text positions. The frozen backbone still supplies contextualized hidden states to both adapters. Determine whether the trained fixed adapter relies on which value belongs to each key, and whether it needs nonuniform weighting inside the four selected slots. [Checkpoint family](MATH_KL_TRANSFER.md) · [Full GovReport](GOVREPORT_PERPLEXITY.md#complete-200-report-results) · [Adapter source](../../scripts/kam_pretrained_adapters.py)

Use the 26 complete WikiText articles with at least 4,097 tokens and 26 different GovReport texts matched greedily by native document length, reserving one exactly 4,096-token input and its 1,024 last targets per source. Match the relative window location within each pair using one shared deterministic fraction and score all frozen panels under the same three fixed-memory KAM seeds. Use identical target order, output projection and full Flash backbone across conditions. These source texts appeared in wider evaluation panels. The mechanistic intervention is new.

| Intervention | Fixed or changed |
|---|---|
| Native | Exact original top-four support selection and learned values |
| Uniform top-four | Keep selected identities and average their four values with equal weights |
| Value derangement | Keep the query, selected identities and weights within each layer. Apply a fixed nonzero cyclic reallocation of values to the selected identities. |
| Common value | Replace every slot's value by the same mean of the learned value bank |
| Residual disabled | Leave the original backbone path untouched |

Later layers may receive changed states due to earlier interventions. The intervention keeps the rule feeding each selected address fixed within an adapter call. Report paired perplexity changes within each source domain and the effective support count and native top weight per adapter layer. Exact invariance under relabeling both key and value is a separate specification. The derangement changes only their association.

A material assignment effect requires at least **1% higher** held-out perplexity under the value derangement, a paired lower bound above zero and positive estimates in at least two seeds in each domain. A uniform-weight simplification requires its paired upper bound below **+0.10%** in each domain. Treat the common value and disabled adapter results as mechanistic controls. Device numeric agreement and an unchanged checkpoint replay are checked before interpreting the interventions.

## Matched value and weight interventions

| Corpus | Native perplexity ↓ | Uniform weights | Value reassignment | Shared mean value | Disabled adapter |
|---|---:|---:|---:|---:|---:|
| GovReport, 26 windows | **5.817** | 6.153 | 6.454 | 6.473 | 6.559 |
| WikiText, 26 windows | **6.854** | 7.126 | 7.385 | 7.407 | 7.485 |

Value reassignment increased perplexity by **10.95% [9.89%, 12.10%]** on GovReport and **7.74% [7.09%, 8.37%]** on WikiText. Every seed showed the penalty in both domains, passing the assignment gate. Uniform weighting among the selected supports raised perplexity by **5.78% [5.10%, 6.48%]** and **3.96% [3.55%, 4.37%]**. It missed the planned simplification gate. The average largest weight ranged from **0.603 to 0.995** across GovReport layers and seeds, and from **0.668 to 0.997** on WikiText. Exponentiated entropy of native support selection counts ranged from **11.8 to 22.7** across these cases, from a 256-slot bank. All native checkpoints replayed exactly after removing the intervention hooks. [Numerical estimates and profiles](../../results/general_benchmarks_evidence_loss/fixed-support-ablation-summary.json) · [Numeric source receipts](../../results/general_benchmarks_evidence_loss/fixed-support-ablation-outcomes.json.gz) · [HPG jobs](../../results/general_benchmarks_evidence_loss/fixed-support-ablation-scheduling.txt)

The fitted model benefits from the learned association and nonuniform read weights on both panels. The disabled and shared-mean arms give the scope within this learned residual. The overall architecture comparison with dot remains the separately matched GovReport and WikiText score. Future capacity reduction can target cold support candidates while preserving the trained weights on retained keys. [Exact common-value and paired relabeling properties](FixedSupportReading.lean)
