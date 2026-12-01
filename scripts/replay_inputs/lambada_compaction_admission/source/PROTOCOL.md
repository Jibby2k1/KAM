# E177 LAMBADA distal evidence add-back

The prior key-removal experiment established the effect of disabling a distant exact target mention in an otherwise complete context. A fresh qualified passage panel tests how much of the full-context advantage can be recovered by restoring that small span alone to the last 32 context tokens.

## Frozen source and paired intervention

Reproduce the 1,214 qualified passage groups, prior pair-locator stream commitment and the exact 384 groups already scored in E171. Compare the excluded identities with the previous source roster commitment and exact hash-verified owner-only group file. Enroll the first 384 of the remaining 830 normalized groups by the independent protocol domain hash. Measure exact normalized passage overlap with all E164 OpenAI test rows and the E171 panel. These checks use one original row per NFKC/casefold/whitespace-normalized text. The source's schema omits book identities. This is passage disjointness within the same author development corpus and inherited qualification, with potential shared books or near duplicates.

Freeze the original full token IDs, target IDs, positions, padding, and A/B pair within each physical batch. Each case contains one distal literal target lexeme and the already locked matched non-target lexical span. These are disjoint contiguous one- or two-token spans in the same 16-token distance bucket, before the most recent 32 context tokens. The non-target span has matched case shape and geometry. Semantic irrelevance was not independently validated. Blinded role assignment uses a separate hash label, and the role map remains with the scorer until the model output seal.

1. **Full.** Every original valid causal key.
2. **Local.** The last 32 context keys and previously teacher-forced target subtokens.
3. **Keep A.** The same local keys plus the locked older A positions.
4. **Keep B.** The same local keys plus the locked older B positions.

Apply the same allowed-key predicate at every backbone attention layer and the dot residual adapter's internal attention. Preserve the token carrier and absolute positional phases across conditions. The KAM bank path is otherwise unchanged. Keep prior target subtokens available to subsequent target predictions only. Invalid all-masked early query rows do not act as keys in any later score and must produce finite internal behavior in the tested path. No synthetic start key is added to the scored row. Require exact paired admission, padding, causal accessibility, source locators, and target label/causal-predecessor roundtrips. The runtime canary must confirm finite logits, exact target-outcome invariance under mutations to inaccessible keys, a generated dependency response at an enabled old key, and compatibility with the same full-context scorer. Native target/foil spans stay solver-blind. This is an evidence sufficiency test under the declared structural intervention. Whole-context needed meaning, selection feasibility and sparse latency are separate questions.

## Locked interpretation

Use untouched Llama on the 384 paired groups for the primary decision, and the same frozen three KAM/dot paired seeds for secondary readouts. Models predict the identical target subtokens in every condition. Report exact whole-word accuracy and summed next-token NLL in nats per word, then average over passage groups. Denote the four NLL means F, L, T and S for full, local, target add-back and sham add-back.

- Untouched intact whole-word accuracy must be at least 45%. The availability check requires L−F at least 0.50 nats per word and paired 95% lower interval above zero.
- Untouched absolute recovery L−T and target-specific recovery S−T must each be at least 0.30 nats per word with paired 95% lower interval above zero.
- The recovered fraction (L−T)/(L−F) must be at least 10%, with its paired 95% lower interval above zero. Use paired means, with the same sampled components in numerator and denominator per draw. A nonpositive denominator in any draw makes fraction inference inconclusive and is counted. Retain negative or above-one observed fractions without clipping. Report the sham fraction and residual full gap separately.

Resample source groups jointly across views with 8,192 deterministic draws. For architecture summaries use the same source draws and paired seed draws across both arms. Report all absolute and paired uncertainty, add-back correct-word outcomes, per-seed changes and KAM–dot interactions as descriptive. Keep the one-primary conjunction as registered. Equality of full and add-back, a general architecture advantage, and oracle-free retrieval are outside the primary result. Generic user queries do not supply this exact target locator.

The existing B8 physical batch ceilings and next-token precision remain fixed. Time the worst admitted widths with all four branches, no truncation, a single eligible HPG GPU, and the measured projection at 20% headroom at or below 3,000 seconds before native outcome inference. CPU-only source qualification and geometry checks are independent of any submission.
