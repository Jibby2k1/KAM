# How large can the matched HotpotQA replication be?

After reserving the staged 256 questions, the same official HotpotQA training shard can supply at most 190 more questions in a balanced, title-disjoint panel under the current evidence and distractor definitions. The next five-point balanced comparison needs more sources or a broader prospective eligibility rule. The staged replication remains blind.

## Count candidates before evaluation

Use the pinned official second distractor training shard and the same question and endpoint rules as the staged study. Require a hard bridge question, a verified earlier title link to the gold endpoint, and a native foil. Check the identity of the supports and foil for all 256 staged questions. Reserve 23,324 prior question IDs, 527 previous source titles, and all 768 distinct source titles from the staged panel. [Pinned official shard](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00001-of-00002.parquet)

For each eligible question, the integer program can keep it once. Each normalized earlier, gold or foil title can occur in at most one chosen question. In a balanced panel the number of linked foils equals the number of unlinked foils. The reported solutions match the integer solver's upper bounds. The support-only sensitivity drops uniqueness for new foil titles within the expansion, while still reserving previous foil titles.

| Eligible panel from the second shard | Linked | Unlinked | Total |
| --- | ---: | ---: | ---: |
| Largest fully disjoint balanced panel before reserving the staged run | 227 | 227 | 454 |
| Largest additional fully disjoint balanced panel | 95 | 95 | 190 |
| Largest additional balanced panel with support-only uniqueness | 95 | 95 | 190 |
| Largest additional fully disjoint panel at the available mix | 91 | 1,144 | 1,235 |

Only 95 linked candidates survive the stitched eligibility and reservation rules. Relaxing uniqueness within the expansion does not change that supply. The largest natural-mix panel is 7.4% linked, so it estimates a different mixture from the balanced design. A future test should predefine that target and estimate its paired variance under that target mix, or add a separate linked-rich source for the balanced comparison. The 1,149-family figure was computed for a five-point effect using the balanced pilot dispersion. [Experimental power estimates](LONG_CONTEXT_FOLLOWUP_DESIGN.md)

The counts establish candidate supply before the tokenizer and the adapter-training overlap audit. They use question provenance and title uniqueness rather than a guarantee of distinct abstract reasoning templates.

[Capacity and solver receipts](../../results/general_benchmarks_long_hotpot/replication-capacity.json) · [Audit implementation](../../scripts/audit_kam_hotpot_replication_capacity.py)
