# Where four-way cached choices start to drift

The LongBench transfer found common errors in two approximate readers that started from the same shared prefix. Separate two causes. A suffix recomputed from a single cached prefix may differ because it uses a different batch or activation shape in the prefix, or because it changes attention accumulation and linear projections in the divergent suffix. Compare always using the whole Flash batch with the original two-part Flash merge and the following interventions. [Parent decision parity and timing](LONGBENCH_V2_CACHE_PARITY.md#held-out-decision-parity-and-latency)

| Cache source | Suffix |
|---|---|
| Single native-width prefix | One fused lower-right causal attention |
| Single 6,144-token prefix | Same suffix kernel and original absolute positions |
| Single 4,096-token prefix | Same suffix kernel and original absolute positions |
| Prefix keys from branch zero of the complete four-way Flash reference | Same native-cut suffix kernel |

The lower-right mask includes the whole prefix and only eligible suffix keys. Key and value copies for the offset kernel count in latency and peak allocation. The last arm is an attribution intervention whose runtime includes the full Flash computation used to supply the reference keys. Preserve every input token and all four answer orders. The synthetic probe checks native Flash dispatch, output error against the suffix of a single whole-sequence Flash call and isolation when another branch changes. [PyTorch causal-bias tutorial](https://github.com/pytorch/tutorials/blob/main/intermediate_source/scaled_dot_product_attention_tutorial.py)

Use all 26 known wrong unguarded source groups and fixed hash-rank selections of 26 close and 26 clear previous agreements. This is a retrospective mechanism panel. First require exact replay of the parent pooled scores in the two unchanged arms. Track choice-set disagreements, pooled score error, latency and incremental peak allocation. A candidate may advance to a fresh test only with at least half of prior failures recovered, at most one new failure in each control band, and at least 10% lower panel p95 than whole Flash. Report any favorable result on this panel as conditional on how it was selected. [Executable protocol](../../scripts/audit_kam_longbench_cache_cuts.py)
