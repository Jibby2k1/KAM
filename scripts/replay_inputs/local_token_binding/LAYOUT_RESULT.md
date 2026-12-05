# The learned lookup depends on how the fields line up

The neighboring-token mixer recovered exact lookup on new layouts when the two fields retained their training format. On a separate set of **2,048** opposite-answer pairs, reversing the two fields in each record alone or putting one filler token between them drove native accuracy close to chance. Reversing both the records and the query kept most of the gain. The model relies on how query and record field positions line up.

![Held layout shifts, native lookup, and forced gold reads](../../../docs/demo/media/local-token-layout-shift.png)

| Same trained supervised dot models | Correct token | Per-world accuracy | Both answers | Both with forced gold |
| --- | ---: | ---: | ---: | ---: |
| Original field order and spacing | 99.84% | 99.96% | 99.92% | 100.00% |
| Reverse field order in the records | 8.37% | 49.19% | 17.85% | 100.00% |
| Reverse field order in both records and query | 93.62% | 94.74% | 92.20% | 100.00% |
| Put one filler token between record fields | 20.46% | 49.44% | 26.32% | 100.00% |

For those three paired seeds, the exact-token losses from reversing records only and adding a gap are **−91.47 [−92.28, −90.66]** and **−79.38 [−84.75, −74.00]** points. Reversing both costs **−6.22 [−8.47, −3.97]** points. The three-seed Student intervals use each seed's paired delta. Under position supervision, identity and SiLU KAM reproduce the large drop from changing one side or adding a gap, with different point estimates. For both KAMs and dot, a forced gold read gives **100%** paired answers in each format under position supervision. The wrong record gives around one third. The read intervention again places the bottleneck before value decoding.

Each intervention preserves the exact multiset of tokens, the value and correct positions, and the target for every input. A symbolic verifier independently recovers the same target from its field tokens in each format. The same-layout raw comparison, age trajectories, and causal removal are in the main report. This diagnostic tests the previously fixed 4,096-update checkpoints after altering input format. It is a follow-up with no refitting. [Main local-binding study](RESULT.md) · [Layout protocol](LAYOUT_PROTOCOL.md) · [Seed-level aggregate measurements](layout.safe.json.gz)

UF DSI L4 tasks **54309693_0–5** completed successfully. Use the main study’s pinned stage and copy `layout_shift.py` and `LAYOUT_PROTOCOL.md` to `layout/layout_shift.py` and `layout/PROTOCOL.md`, respectively. Verify `LAYOUT.sha256` and run `layout.sbatch` on the frozen fit outputs. To regenerate the figure use `python -B plot_layout.py layout.safe.json.gz FILE.png`.
