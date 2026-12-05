# Native next-byte comparison

All models train from scratch on 131,072 article-bounded 129-byte WikiText-103 windows. The first byte in each supplies context and the other 128 supply targets. Each seed fixes one order across all model arms, for 4,096 updates and 16,777,216 targets. The ordinary test includes 9,941 deduplicated windows over 61 articles, totaling 1,272,448 targets. The split removes matching normalized article titles and bodies, and exact shared 129-byte windows in the aligned source construction. Historical use of this test motivates the designation historical publisher benchmark. Exact alignment leaves possible overlap at different byte offsets. All data stayed on HiPerGator. [Source retention, inventory and stage jobs](SOURCE_METHOD.md)

## What the models compare

Nine model configurations combine widened dot, KAM with untransformed query/key inputs, and KAM with norm-preserving SiLU query and key transforms with three causal front ends. The front contributions initially equal zero. The first mixer uses all 32 embedding channels at each of six lags. The 16-lag mixer projects each old embedding to 11 shared coordinates before applying a separate linear tap at each lag. The GRU recurrence uses 28 state channels. The front weights total 6,144, 5,984, and 6,104, respectively. The wider local arm measures longer access under a similar parameter budget.

The 16-lag front sees a longer window with fewer coordinates at each lag. A change in the kernel of the shared 32-to-11 embedding projection leaves every tap unchanged. Rank-nullity guarantees at least 21 such continuous embedding directions for any shared projection. Lean verifies both statements. This is specific to the front-end contribution, while the decoder also consumes the original token embeddings and can attend throughout the prefix. The claim makes no assertion that two actual byte embeddings vary along one of those directions. [Lean proof and axioms](LocalBottleneck.lean) · [Axiom audit](byte-lean-verification.txt)

## What the interventions measure

The older-cue comparison starts with natural repeated words and changes one earlier occurrence. The sham changes a comparable non-cue word using the same replacement. The target, context width, final 16 bytes before the target, case pattern, and edit byte count agree. This comparison measures the effect of editing an earlier matching word versus a nearby edit. A prediction with access only to the most recent 16 bytes, at their original absolute positions, is invariant.

State swaps then restore only the clean recurrent contribution at the positions used to predict the edited input's target word. The identical vectors moved earlier are a placement comparison. The reciprocal swap moves the edited contribution into the original input. The third diagnostic recomputes the recurrent contribution from 16- or 32-byte histories while the decoder and its attention still see the entire sequence. The latter changes the state distribution by resetting it. Its effect measures the result of that intervention on these predictions. Model comparisons and fixed-checkpoint interventions remain separate.

[Native prediction protocol](PROTOCOL.md) · [Lexical comparison](CUE_PROTOCOL.md) · [History caps](HISTORY_PROTOCOL.md) · [Count reference](COUNT_PROTOCOL.md)
