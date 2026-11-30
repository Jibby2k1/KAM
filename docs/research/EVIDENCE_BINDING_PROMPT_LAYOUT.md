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
