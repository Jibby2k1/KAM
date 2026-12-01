# Hide sentence context without changing the prompt tokens

Use the same 48 frozen SemEval pairs and the same Llama weights, token IDs, positions and batch shapes. Give both main arms contiguous four-dimensional Boolean causal masks. The ordinary mask allows all original visible keys. The hidden mask blocks sentence tokens whose tokenizer offsets lie wholly outside the two marked spans. Leave the marks, their contents, question, relation, answer options, and prompt framing available. The masked intervention removes semantic access at every decoder layer. It preserves position and can retain tokenizer-boundary cues.

| Arm | Both directions exact | Pooled source accuracy | Binary NLL |
| --- | ---: | ---: | ---: |
| Ordinary explicit mask | 28/48 | 79.17% | 0.70367 |
| Hidden unmarked context | 14/48 | 64.58% | 0.90547 |
| Hidden IDs replaced under the same mask | 14/48 | 64.58% | 0.90547 |

The paired drop is **29.17 points [16.67, 41.67]** across four fixed families and passes the registered context-use rule. A/B logits before removal match the stock path **768/768**. That stock run reproduces all 384 previously signed margins exactly. Replacing every hidden token ID leaves all **768/768** masked A/B logits identical. The mask blocks 5,948 token instances, with 1–39 per prompt and 13.37% of all prompt tokens across the batch roster. Boundary-straddling tokens retain visibility. The result measures dependence on unmarked sentence tokens in the frozen matched design. [Aggregate](receipts/aggregate.json) · [Prior comparison](../semeval_frozen_reader_comparison/README.md)

The CPU verifies explicit mask geometry and exact Transformers 5.14.0 passthrough before generation. The ordinary/hidden pair uses the same explicit mask representation and attention interface. CUDA kernel choices are unprofiled. The original queued approach was retired before execution to keep the two main arms on the same explicit interface. Final Joel Harley job **53705373** completed in **54 seconds** on one RTX PRO 6000. [Protocol and limits](protocol.json) · [Scheduler receipt](receipts/scheduler.txt) · [Lean locality result](../masked_key_isolation/README.md)

~~~sh
tool=scripts/replay_inputs/semeval_fixed_token_attention_access
python3.11 -B "$tool/verify_public.py"
~~~

For exact score replay, use an authorized copy of the earlier private trial root and frozen model, with a new private work directory and the named binary. The batch file records the three steps. The receipts and checksums contain aggregate statistics and commitments.
