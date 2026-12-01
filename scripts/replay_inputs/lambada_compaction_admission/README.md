# E182 · Fixed-mask physical compaction stopped on the generated GPU gate

The run compared the original masked, padded carrier with a shorter carrier that keeps exactly the same visible tokens, given their original position IDs. Local tiny Llama SDPA trials with untouched, KAM and dot paths passed the frozen generated fixture. The actual BF16 HPG run stopped in the first untouched-Llama generated admission at the prespecified word-NLL and exact greedy check. The exception combines those two conditions, so this job does not identify which triggered the stop. The comparison never progressed to the 384 native passages. [Frozen protocol](source/COMPACTION_PROTOCOL.md) · [Generated CPU receipt](source/fixture-receipt.json) · [Scheduler and gate receipt](receipts/slurm-and-admission.txt)

One Joel RTX PRO 6000 was allocated for **23 seconds** in job **53740482**. Runtime identity and the generated state were loaded. The error precedes the branch that opens the native wire, and no completed admission, native aggregate or success receipt exists. This is a generated numerical admission stop. The registered full-vocabulary identity, saved time and practical held noninferiority endpoints remain unevaluated.

A separate generated-only diagnostic can identify the first stage where two layouts numerically diverge. Runtime and partial checks should be emitted before any diagnostic gate so that a stopped trial retains evidence. [Exact causal compaction with matching original positions](https://github.com/Jibby2k1/KAM/tree/main/scripts/replay_inputs/causal_visible_compaction_lean)

```sh
shasum -a 256 -c SHA256SUMS
cd source
shasum -a 256 -c SOURCES.sha256
```

The bundle preserves the source that actually ran, including the previously checked E177 operator and its independent pinned source receipt. It contains generated fixtures, protocol and scheduler evidence.
