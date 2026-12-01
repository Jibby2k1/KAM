# ContractNLI donor qualifier screen

The original selection used whole publisher spans at a fixed isolated token width, with disjoint donor windows, low padding, and a deterministic tie-break. The repair preserves that geometry and screens out explicit definition, exception, condition, and cross-reference phrases. The primary control also preserves the exact multiset of borrowed-token counts for the two donors. That control isolates the effect of a veto from changes in donor padding. The relaxed 0–8-token check measures how much capacity the exact padding constraint costs.

The source census reran the pinned sampler to exclude all eight original pilot families. It held the contract, hypothesis, whole official witness, and display width fixed for each of the 667 remaining deduplicated source rows. Source candidate counts describe geometry feasibility. Reviewers would still need to judge relevance and sufficiency on the actual text.

| Source condition | Rows with two donors | Already clean under original order | Flagged baseline pairs replaced | Rows without a pair |
| --- | ---: | ---: | ---: | ---: |
| Original geometry | 667 | 398 | — | 0 |
| Screen with exact matched padding | 413 | 398 | 15 | 254 |
| Screen with any original 0–8 padding | 555 | 398 | 157 | 112 |

The original order selected 329 marked donors among 1,334. A marker appeared on at least one donor in 269 rows. Exact-pad screening replaces both donor slots with a clean pair in 15 flagged rows, including 12 entailment rows and three contradiction rows. Removing old pilot families leaves 199 entailment and 71 contradiction families with an exact-pad screened pair. Four disjoint geometry-matched hypothesis pairs still exist in that screened pool.

The exact-pad screen is usable as an admission gate for a fresh blinded feasibility study. A changed-only comparison of four replacements per class is arithmetically infeasible because the contradiction lane provides only three replacement rows before family grouping. The broader padding sensitivity has 39 contradiction replacements and changes a potential readability cue. Its future use would require a separately locked padding-matched design and role-revealing marker checks.

Treat the lexically screened donors as candidates. Explicit phrases are imperfect proxies, and the prior local witness recovery supplies a separate bottleneck. A later review would still need to recover the official witness given exactly the text the model sees, confirm contextual donor irrelevance and rule out missed definitions or exceptions in both stores. A geometry census alone provides no estimate of those endpoints.

A matching phrase is a reason to abstain from admitting the donor into the candidate pool. Independent review still determines whether a marked qualifier is relevant and whether an unmarked donor carries pertinent information. Treat the flexible-padding count as a separate scope sensitivity.

## Verify the sealed aggregate

```bash
python3 -B scripts/replay_inputs/contractnli_donor_screen_census/verify_receipt.py
```

The verifier requires only the standard library and public files. `census.py` archives the exact source program. A raw recomputation uses the pinned original sampler, publisher training member, and tokenizer documented in the plan, plus the original private layout. The release contains no reviews, role-blind excerpts, scorekeeper maps, case IDs, or model outputs. [Count-only receipt](../../../results/general_benchmarks_evidence_loss/ld-contractnli-donor-screen-census.json)
