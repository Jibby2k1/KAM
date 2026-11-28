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

## Power for each available comparison

In the previous 8K pilot, the output-selected mask improved mirrored retrieval by 31.25 points on 64 linked families and 2.60 points on 64 unlinked families. Use the within-stratum paired dispersion of seed-averaged outcomes. For target linked weight $w$, the planned variance is $w^2 s_L^2/n_L+(1-w)^2 s_U^2/n_U$. The estimates below use a two-sided 5% test and 80% target power, conditional on the pilot variance and independent question families.

| Design | Minimum detectable effect at 80% power | Power for a true five-point effect |
| --- | ---: | ---: |
| Staged balanced 256 | 10.33 points | 27.36% |
| Staged plus maximum balanced additional, 446 | 7.82 points | 43.28% |
| Additional available mix, 1,235, weighted to its 7.4% linked share | 4.91 points | 81.34% |
| Same 1,235 cases estimating a 50/50 target | 8.57 points | 37.26% |

The pilot effect reweighted to 7.4% linked is 4.71 points. That estimate concerns the eligible source mix. It supplies no outcome for the staged panel. The fresh balanced 256 tests the earlier large effect, while the larger available-mix design would address a separate population.

## Extending the source to both official training shards

Repeat the exact capacity calculation after adding the pinned first shard and keeping the same reserves. Across both shards, at most 406 more balanced questions qualify, bringing the staged plus additional balanced design to 662. Its estimated 80%-power effect is 6.42 points, and its power for five points is 58.77%. The largest available-mix expansion contains 188 linked and 2,230 unlinked questions. At that 7.78% linked share the 80%-power effect is 3.51 points, with 97.88% estimated power at five points. The reweighted pilot effect is 4.83 points. The larger source can support an available-mix test even though a five-point 50/50 test still needs more linked evidence. [Pinned first shard](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00000-of-00002.parquet)

## An independent source for linked distractors

Apply the same native endpoint and foil rules to compositional and inference questions in the archived 2WikiMultiHopQA development release. Before selection, reserve 3,492 questions and 6,984 supporting titles recovered from model and fixture records of eight prior 2Wiki studies. Also reserve the earlier and staged HotpotQA titles. Each candidate must use three distinct titles, and selected candidates have distinct normalized question wording. The published 2Wiki source uses authored reasoning templates, so title and wording disjointness do not establish independence of the underlying reasoning templates. [2Wiki source methods](https://aclanthology.org/2020.coling-main.580/)

The maximum balanced set after both exclusions is **336 questions**, evenly split between native linked and unlinked foils. The maximum at the available source mix contains 1,136 questions, with 158 linked. Reserve a separate 2Wiki transfer panel before tokenizing any future inputs. Evaluate its source effect separately from HotpotQA, whose paired dispersion sets the power numbers above. The 2Wiki count precedes the final tokenizer and adapter-overlap checks. [2Wiki capacity and source digests](../../results/general_benchmarks_long_hotpot/twowiki-replication-capacity.json) · [2Wiki capacity code](../../scripts/audit_kam_twowiki_link_capacity.py)

The compact reservation receipt contains published-dataset IDs, historic archive fingerprints and hashes of excluded HotpotQA titles. Give it to the capacity script with `--reservations` to replay both counts from the same pinned 2Wiki parquet. [Reservation receipt](../../results/general_benchmarks_long_hotpot/twowiki-archive-reservations.json.gz)

[Capacity and solver receipts](../../results/general_benchmarks_long_hotpot/replication-capacity.json) · [Audit implementation](../../scripts/audit_kam_hotpot_replication_capacity.py)

[Paired stratum power calculation](../../results/general_benchmarks_long_hotpot/replication-stratified-power.json) · [Replay script](../../scripts/analyze_kam_hotpot_stratified_power.py)

[Both-shard solver receipts](../../results/general_benchmarks_long_hotpot/replication-capacity-both-shards.json) · [Both-shard power analysis](../../results/general_benchmarks_long_hotpot/replication-power-both-shards.json)
