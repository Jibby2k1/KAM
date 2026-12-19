# When the memories agree, what should the reader keep?

[Move the memories](https://www.raulv.dev/KAM/mean.html) · [Try the three-vote rule](vote.py) · [Why hindsight overstates opportunity](conditional/) · [What differences erase](centering/) · [All benchmarks](../../BENCHMARKS.md)

Suppose three earlier passages ended with the same two tokens as a new passage. Each has a vote for what came next. If all three agree, comparing them by subtraction can erase their most useful feature.

**A simple vote improved a frozen language model on all five previously examined text panels.** Saving the earlier model predictions as well brought little additional improvement. Separating the training roles of a learned router changed which examples it favored, with no reliable gain on the external texts.

![The votes, the full error correction and an oracle compared at two budgets](effects.svg)

## 1 · Give the reader three votes

We froze a two-block dot reader after 216 updates, using the same six starts and frequency initialization as in the [earlier study](../symmetry/). A separate memory bank contains 57,323 positions from 644 Web hosts. At index two or later within a window, look for the last two visible token IDs. Keep the first occurrence from each host, then take the first three distinct hosts in a fixed random order. Leave predictions alone if the bank cannot provide three matches.

Requiring the same position reached only **1,199 of 67,927** predictions. Allowing the two tokens to appear anywhere reached **16,973**. Of these, 3,251 had the correct continuation in the three votes. The rest can incur a loss. We count all positions, including skipped ones. [Coverage](coverage.csv) · [Overlapping and newly eligible subsets](coverage-scores.csv)

Let $p$ denote the original probability vector and $f_j$ the fraction of votes for token $j$. Add $f$ to the logits. Equivalently, multiply the probability of each voted token by $e^{f_j}$, then normalize. If two donors vote for A and one for B, the odds of A relative to B increase by $e^{1/3}$, about 1.40. The actual log probability saved on outcome $y$ is

$$
f_y - \\log\\left[1 + \\sum_{j:f_j>0} p_j(e^{f_j}-1)\\right].
$$

The second term charges for increasing the voted probabilities. When all three votes miss, the first term is zero and the charge remains. This calculation needs only the probabilities of tokens receiving votes. The [example implementation](vote.py) verifies it against a full softmax correction.

| All-token score | Web | Four technical sites |
|---|---:|---:|
| Base perplexity | 228.54 | 239.41 |
| Vote after matching the most recent token, same eligible positions | 227.79 | 239.18 |
| Vote after matching both tokens | **223.79** | **235.67** |
| Mean of the three donor errors | 223.75 | 235.62 |
| Base → two-token vote, top-one accuracy | 9.55% → 10.14% | 9.62% → 10.08% |

The two-token vote saved .010198 and .007708 bits per byte, respectively. It cleared both adjusted checks against the original reader and the one-token vote. The same three-vote budget and coverage apply to both lookup rules. The second token changes the eligible memories. A direct blend of empirical frequencies and model probabilities is a different intervention and performed poorly on technical writing.

## 2 · Do we need each donor's original forecast?

A donor's prediction error is its one-hot observation minus its original probability vector. Adding the mean error therefore adds the same vote as above, then subtracts the three original forecasts averaged together. We crossed three vote choices with four forecast choices.

![Contribution of the matched forecasts with adjusted uncertainty intervals](votes.svg)

The vote by itself recovered **99.19% on Web and 98.70% on technical text** of the average log-loss saving from the full error. These are ratios of family means. Subtracting the donor forecasts added a small positive amount in all six starts. Both interval checks included zero in both families. The extra term reduced gains when the right answer appeared in the votes and softened losses when it was missing. This leaves the additional value uncertain.

[Scores](votes.csv) · [Six starts](starts.csv) · [Twelve comparisons](vote-contrasts.csv) · [Vote and forecast interaction](interactions.csv). In these files the first character chooses the vote and the second chooses the forecast subtraction. W means two-token lookup, R means one-token lookup, S means the current forecast, and 0 omits a term. WW is the full mean error, W0 is the simple vote. All forecasts use the same reader.

## 3 · What can a centered router achieve?

For a query, one donor acts as a reference. The router judges which of the other two donors fits the query better. Their residual difference gets multiplied by the assignment probability minus one half. Average over the three ways to choose the reference. These centered coefficients sum to zero. Add the same vector to all three errors and their differences cannot change. The [formal example](centering/) uses three distinct errors and the same total absolute donor weight for both methods.

This matters when the observations agree. Among the 16,973 matched queries, 794 had unanimous votes. At the original update scale these cases contributed +3.028 thousandths of a bit per byte to the pooled advantage of averaging over the centered upper bound. The advantage on the full panel was only +1.833. On the 13,079 positions with three different observations the contribution was −1.983. Pooling here weights by total bytes across sites.

**The size of the allowed correction changes the comparison.** The centered rule originally allows at most two thirds of a unit of absolute donor weight, while a full mean spends one. Give the router the answer and let it choose each assignment separately. The [concavity bound](../symmetry/bound/) brackets the best possible saving. Here the bracket uses one feasible sign edit or abstention and the tighter of the tangent bounds at zero and the sign edit.

| Allowed change | Web mean | Web oracle range | Technical mean | Technical oracle range |
|---|---:|---:|---:|---:|
| Original | 10.281 | 7.934–7.953 | 7.810 | 6.532–6.550 |
| Equal weight limit of 2/3 | 6.976 | 7.934–7.953 | 5.326 | 6.532–6.550 |
| Equal weight limit of 1 | 10.281 | 11.730–11.788 | 7.810 | 9.635–9.689 |
| Mean scaled to the centered logit radius | 4.979 | 7.934–7.953 | 3.934 | 6.532–6.550 |

Numbers are thousandths of a bit per byte saved, with oracle ranges rounded outwards. At the original settings the mean exceeded the upper bound on both family averages. The technical difference was uncertain under donor resampling. Every matched budget reversed the point comparison on every site. The oracle knows the answer, so this reversal gives no deployable router. [Budget calculations](budgets.csv) · [Patterns](patterns.csv) · [Original paired differences](mean-contrasts.csv)

There is also a precise reason to distinguish information from opportunity. At a fixed visible context let $P$ be the reader's forecast and $Q$ the true conditional distribution, including what can be known from memory. For each allowed donor difference $A$, hindsight can use the sign of $A_y-P^T A$ after seeing the answer. A predictive rule must choose in advance. The average absolute value can be large even when the signed average vanishes.

For the relaxed centered assignment family **an edit with positive expected log gain exists exactly when at least one difference has nonzero projection onto $Q-P$**. If the direction is informative, taking a sufficiently small step can improve the expected score. The theorem assumes access to the true conditional law in this existence argument. It gives no guarantee that a data-limited learner can infer the sign. [Derivation and Lean proof](conditional/)

## 4 · Did the projected metric learn the sign?

We separated the 644 bank hosts into four equally sized groups. A host could supply queries, references, first candidates or second candidates. We obtained 670 complete quartets. On the same rows, six fitting conditions crossed three learning criteria over six starts, for **108 small projections**. Each projected 48 frozen features to eight coordinates and trained for 32 full-batch Adam updates. The complete comparison computed all 12 query and reference arrangements. Fixed roles masked the other arrangements. The arithmetic was matched but complete enumeration supervised more query positions.

![Training and external effects for alignment, likelihood and conditional entropy](roles.svg)

Separating roles broke the [previous symmetry](../symmetry/proof/). At update 32, maximizing a narrow conditional matrix entropy saving favored the reference strongly. Direct query alignment and log likelihood favored the query. Inference gave each of the three available donors a turn as reference. Neither the centered correction nor its addition to the fixed mean earned a qualifying improvement. All 60 planned comparisons remained unresolved. The largest absolute difference was .000195 bits per byte, below the .001 practical threshold.

[Training trajectories](traces.csv) · [External checkpoints](trajectories.csv) · [Exposure to fitting rows](exposure.csv) · [Learned comparisons](routing.csv). Complete enumeration, random roles per cell, a reference permutation, a shuffled association and a matched random update were controls. The random role arm was descriptive. At inference 6,277 queries had a training suffix group and 4,028 overlapped a fitted donor row. The external query positions themselves were separate.

## What the evidence supports

These are adaptive diagnostics on previously examined data with a fixed three-donor draw. Web comprises 33,064 targets on 384 host groups. Technical comprises 34,863 targets from Godot, OpenTelemetry, Electron and Creative Commons Open Source. Each technical site contributes equally to its family average. Perplexity exponentiates the mean token log loss. Evaluation and bank windows used separate records. Shared authorship, similar passages and common Web provenance remain possible.

For the vote ablation, the two interval checks each used 50,000 paired resamples after averaging starts. One resampled Web hosts or project publication days and their byte denominators. The other resampled whole donor triples with fixed original byte denominators. We used percentile tails .025/24 for 12 contrasts across two checks. Directional decisions also require five consistent starts and stable signs under single omissions. The practical floor is .001 bits per byte. The learned comparison used .025/60 tails for each separate check across its 60 contrasts, with both checks required. These checks condition on the fitted models and bank. They leave dependence through shared hosts and other reused memories.

The demonstrated gain is a **lookup added to a frozen dot reader**. The study establishes neither a learned KAM advantage over dot attention nor an improvement to pretraining itself.

## Reproduce the checks

Run `python3 verify.py` for the sparse example, aggregate arithmetic, decisions and proof receipt counts. Run `python3 plot.py` and `python3 learning.py` for the comparison and learning figures, then `node test.cjs` from the checked-out repository to exercise the lesson. The proof folders give Lean build instructions. Of 90 checked statements, 21 are reused and 69 are new. The public data are aggregate scores. Independent replays also checked the original positions and bootstrap draws privately. Full retraining requires the original source material and reader checkpoints.
