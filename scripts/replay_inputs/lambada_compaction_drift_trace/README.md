# E186 · The first BF16 compaction difference is in key projection

The generated GPU diagnostic reproduces the earlier refusal to admit the two physical layouts. For original untouched Llama in the default attention lane, the first add-back fixture changes one of ten target argmaxes despite word-NLL drift of **0.08221** nats, within the 0.125 limit. The other add-back fixture changes one argmax and reaches **0.12865** nats. Those observations identify both components of the earlier compound admission failure. [Original scope](source/DIAGNOSTIC_PROTOCOL.md) · [Untouched raw outcome summaries](receipts/pretrained-default_sdpa.json)

All **18** comparisons verify the same visible token IDs, original positions, allowed ordered attention keys and target coordinates. Each physical layout repeats bitwise. Instrumented logits match the original uninstrumented variant and mutating excluded physical IDs preserves the reference target logits. The first observed numerical difference in all 18 comparisons is **layer 0 K projection**, after identical visible embedding, input-normalization and Q-projection states. For that first K projection, about **25.1%** of the compared BF16 values change, with maximum absolute difference **0.0625**. The checked projections occur before the attention read. This trace identifies the first observed difference. It leaves the precise GEMM dispatch and its cause for a focused operator replay.

| Attention lane | Paired views | Target argmax differences | Largest word-NLL drift | Views missing the compound gate |
| --- | ---: | ---: | ---: | ---: |
| Default SDPA dispatch | 9 | 8 of 90 | 0.14506 | 7 of 9 |
| Forced SDPA Math | 9 | 9 of 90 | 0.09952 | 7 of 9 |

Both lanes are BF16 Llama paths. The control forces only the SDPA backend and leaves projection precision untouched. The default lane retains the original enabled backend policy. The actual chosen default kernel is outside the trace. The exact mathematics applies when visible tokens feed the same row operation. Native fused BF16 projection varies across these physical shapes while preserving its own same-shape repeatability. [Exact position-preserving compaction proof](https://github.com/Jibby2k1/KAM/tree/main/scripts/replay_inputs/causal_visible_compaction_lean) · [Generated trace seals](receipts/terminal.json)

One Joel RTX PRO 6000 job **53741650** takes **0:55**. It uses one generated seed with three fixed model conditions and three restricted views. The runner has no native wire or role-map argument, and no native scoring or held latency result follows. [Scheduler accounting](receipts/slurm-accounting.txt)

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify_public.py
```
