# Does the assignment need to be near the decision?

On the contextual control, the same untouched Llama checkpoint resolved more bindings from candidate titles than from full passages. The two-candidate E5 read then recovered every passage once given the correct title. Compare the placement of the task, titles, and full passage bodies while keeping the token sequence within each block fixed. [Contextual diagnosis](EVIDENCE_BINDING_CONTEXTUAL_CONTROL.md#hipergator-results)

Freeze 192 new HotpotQA and 192 new 2Wiki article pairs. Reserve all prior question IDs and known article aliases from the fit, validation, factorial, and language-shift studies. Keep both source supports for each fresh article disjoint. Use both A/B orders and all four combinations of familiar and new grammar and role words. Construct independent token blocks with their own labels and delimiters. Preserve order inside each block and keep the same block multiset in all four full-length arms.

| Policy | Blocks in prompt order |
| --- | --- |
| Body last | Task and assignment, title roster, full passage text |
| Body first | Full passage text, task and assignment, title roster |
| Roster last | Task and assignment, full passage text, title roster |
| Task last | Title roster, full passage text, task and assignment |
| Titles only | Task and assignment, title roster |

Because the body-first and body-last arms preserve the relative order of the task and roster, that is the primary comparison. Measure complete quartets and mirrored view recovery. Adopt a location effect if body-first improves complete quartets by at least **10 points** with a paired article-bootstrap lower bound above zero on both corpora. The lower bound after subtracting titles-only scores must be above −5 points to claim that moving the body recovers the compact policy's quality. Report other orders, especially unseen grammar, as secondary. Also report accuracy when the two signed margins are averaged before ranking. The strict primary endpoint still requires separate correctness in both orders. Use only frozen Llama 3 8B Instruct and a fixed A/B readout. Batch the two presentations together and report prefill latency for each arm at the same warm conditions. The matched token control changes the position of evidence and response cues on authored assignment prompts. [Protocol and evaluator](../../scripts/eval_kam_binding_prompt_layout.py)

## Results on disjoint articles

Both frozen panels reached all 192 pairs with no known shared support titles. Body-first versus body-last changed strict complete-quartet recovery by **+5.47 points [−1.17, 12.24]** on HotpotQA and **+22.14 [14.97, 29.43]** on 2Wiki. The preregistered two-corpus location claim missed. Both body-first arms exceeded titles-only on strict choices. Full-length variants had effectively the same measured prefill time within each corpus.

The pooled secondary endpoint revealed much higher evidence recovery. Explicit candidate titles and the fixed label definition were shared by all arms. Pooled titles-only reached **100.00%** on familiar wording in both sources and **88.02%** on unfamiliar grammar and roles for HotpotQA, **95.83%** for 2Wiki. With passages placed last those endpoints reached **99.48%/89.06%** and **100.00%/97.92%**. Placing the title roster nearest the decision could drive strict recovery below 5% even when pooled recovery remained over 80%. This demonstrates that prompt layout affected answer-order stability more than the pooled comparison in this experiment. Titles-only p50 was **85.2/84.9 ms** for 16 presentations versus **210.0/192.3 ms** with bodies last. [Exact layouts, margins and timing](../../results/nonlinear_qk_evidence_binding/prompt-layout-summary.json) · [Original GPU receipts](../../results/nonlinear_qk_evidence_binding/prompt-layout-outcomes.json.gz) · [Slurm accounting](../../results/nonlinear_qk_evidence_binding/prompt-layout-scheduling.txt)
