# Replicate final-logit rounding on two byte corpora

Use six frozen, 10,000,128-parameter checkpoints with learned key shaping in all three layers and identity queries. All six checkpoints reach 4,883 updates and 10,000,384 target bytes. The three WikiText fits and three TinyStories fits use independently selected fixed development panels of 16 windows per corpus with 16 query sites per window. Each reference reproduces its original 256-window development aggregate exactly. The factorial changes arithmetic at the named sites in a shared FP32 scaffold with identical rounded key endpoints.

The final-logit-only cast passes the signed central-gap recovery criterion at both radii for all three seeds and both directions on **both corpora**. First-layer attention-output casting alone passes in zero seeds. The table gives fixed-seed means for the shaping direction and the fraction of the native-minus-scaffold central gap recovered by the final-logit-only cast.

| Corpus | Radius | Rounded keys, FP32 | Final logit cast | Native BF16 Flash | Central gap recovered |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiText | 0.050 | 0.013853 | 0.021126 | 0.022845 | 80.9% |
| WikiText | 0.025 | 0.013481 | 0.033046 | 0.039504 | 75.2% |
| TinyStories | 0.050 | 0.007525 | 0.017429 | 0.019761 | 80.9% |
| TinyStories | 0.025 | 0.007506 | 0.029483 | 0.042936 | 62.0% |

The random-direction gap recovered is **76.1% / 54.0%** on WikiText and **82.7% / 63.2%** on TinyStories at the same radii. At radius 0.025, the shaping-direction midpoint terms with final-logit casting and native BF16 are **0.03132 / 0.08261** on WikiText and **0.02872 / 0.08552** on TinyStories. The result localizes a repeatable part of the readout diagnostic. The source study uses six development fits and leaves a substantial native midpoint residual.

**HPG receipt.** UF DSI L4 job `53772035` completed in 16 seconds, exit `0:0`. The actual application took 11.59 seconds. Run `python3 -B verify_e277.py` from this directory to recheck the signed decisions, per-lane fixed-seed means and all recorded digests of the two output receipts.

[Registered protocol](source/PROTOCOL_E277.md) · [Aggregate](aggregate.json) · [Independent verification](independent-verification.json) · [Original first-layer arithmetic control](../wikitext_fisher_downstream_rounding/README.md) · [Checksums](SHA256SUMS)
