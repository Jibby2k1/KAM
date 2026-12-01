# Issue-clock ranking at continuous cutoffs and discrete ticks

Two records for the same typed key have issuer times $a<b$. A query cutoff is inclusive. With a later-minus-earlier margin $h(q)$, a strict earlier choice for every $a<q<b$ and strict later choice for every $q>b$ force $h(b)=0$ if the margin is continuous at $b$. The proof also gives correctly signed margins of arbitrarily small magnitude on each open side. An exact rule that picks the later row on ties still reproduces the two-record reference when $q>a$. A separate earliest-time check returns no row before $a$ and the earlier row at $a$. Either sign is possible at a tied margin under any nonzero absolute perturbation allowance.

A discrete clock with minimum positive gap $\delta$ permits a uniform separation. Use the typed score
$$s(q,t)=t-\lambda\max(0,t-q).$$
An eligible record has $s(q,t)=t$, preserving the exact issue gap between eligible records. If $0\le t\le T$ and a future record is separated from the query by at least $\delta>0$, its score is at most $T-\lambda\delta$. Therefore, when $\lambda\delta>T$, the most recent eligible record is ahead of every strictly older eligible or future rival by at least
$$\min(\delta,\lambda\delta-T).$$
This uses the gap between any two distinct issue times and between the cutoff and any future issue. If each computed score has absolute error at most $\epsilon$, a strict $2\epsilon<\min(\delta,\lambda\delta-T)$ preserves the ranking.

On the grid $0,\delta,2\delta$, use the middle tick as cutoff and put the records at the two endpoints. At $\lambda\delta=2\delta$ the ineligible record ties the eligible record, so a later-on-tie rule alone goes wrong. Below that threshold it wins strictly. On a real clock, for every fixed finite $\lambda$, the same penalized score gives some ineligible later record a strictly higher score at a cutoff in $(a,b)$. The exact margin at $b$ is $b-a>0$, and continuity extends its positive sign to some cutoffs immediately before issuance.

The typed numbers, their precision bound, and any distinct row-ID tie resolution are inputs. The score theorem assumes at least one eligible candidate for a positive choice. Absence requires an eligibility check for a general roster. Distinct records at the same issue time require a separate tie rule. Clock interpretation from language and learned retrieval accuracy are outside this guarantee.

## Replay

Lean 4.23.0 with Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6` compiles 19 statements with warnings as errors. The audit uses only `propext`, `Classical.choice` and `Quot.sound`. A separate fixture checks 57,330 exact-rational grid comparisons, adversarial score errors, boundary ties and continuous-cutoff counterexamples. [Source](TemporalClockRank.lean) · [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/temporal_clock_rank_lean/check.sh "$mathlib" "$lean" "$lake"
```
