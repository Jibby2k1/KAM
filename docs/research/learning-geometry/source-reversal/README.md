# Better ranks and opposite effects on loss

**The primary reversal test failed on software manuals.** Shrinking Adam’s second moment once hurt immediately on both fresh panels. After 31 further updates, keeping the edited history improved loss on research project descriptions and made loss worse on software manuals. Restoring ordinary history largely removed the manuals penalty. Both scorers ranked the right token higher on average and guessed it correctly more often on both sources.

![Rank and probability effects](rank.png)

|Source and scorer|Loss saved, millinats per token|Perplexity, ordinary → edited|Top-one accuracy, ordinary → edited|
|---|---:|---:|---:|
|Manuals dot|−72.41 [−99.79, −52.52]|814.47 → 875.64|5.10% → 5.27%|
|Manuals radial|−74.31 [−102.60, −54.18]|813.42 → 876.16|5.10% → 5.30%|
|Projects dot|75.48 [66.43, 84.00]|366.20 → 339.58|8.99% → 9.63%|
|Projects radial|74.21 [65.82, 82.41]|365.15 → 339.03|9.01% → 9.65%|

The joint loss and log-rank reversal passed only for the squared-gradient edit on projects. The secondary joint edit failed the reversal criterion in both panels. The tables compare edited and ordinary histories at the same training age. Perplexity is the exponential of the mean next-piece loss. These are small local decoders.

## How can the correct token climb and lose probability?

With observed token probability p and rank r, the r leading tokens each have probability at least p. Thus rp ≤ 1. The loss splits exactly into log r and a nonnegative remainder −log(rp). On manuals, dot gained 27.85 millinats in log rank but lost 100.26 in the remainder. This accounting alone cannot tell us whether the model became overconfident. A positive scalar change in logit scale preserves ranking.

## Evidence and limits

Each panel contains 256 fresh works with 150 targets per work. The same works were evaluated at edits 33, 65 and 97. Six starts crossed with four batch orders. The intervals use 100,000 paired resamples over starts, orders and manuals or 133 project calls, adjusted for 96 comparisons. Shared organizations can induce residual dependence. Both source families appeared in earlier research, with other works. No durable pretraining improvement or radial advantage follows.

The audit checked 48 trajectories, 144 identity shams and 288 initial edits, and verified [all tests](tests.csv) and [scores](scores.csv). The accuracy correction restored the 450-target denominator across three evaluations. It changed 32 accuracy rows. Loss and rank were identical. The linked tables use the corrected denominator. The 24 jobs used 1,174 L4 seconds.
