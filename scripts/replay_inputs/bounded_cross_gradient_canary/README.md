# Qualify a bounded cross-block gradient edit on a fresh tape

To cap the effect of the normalization cross-gradient, measure the stock auxiliary norm and the norm of the cross-gradient after pulling it back to encoder parameters. Limit the common edit magnitude so the added or subtracted vector has at most half the stock norm. Restore the exact measured stock norm in both arms. The real arithmetic gives radial restoration factors in **[2/3, 2]**. The physical checks separately require FP32 norm agreement and a meaningful direction split. [Exact cap and equality cases](../bounded_cross_restoration_lean/README.md)

On a fresh **720-episode** generated tape, each of the six lanes qualifies on **48/48** timed updates. Each native lane reproduces its stock optimizer gradient and state bits for the two audited steps. The minimum measured separation across all timed lanes is **0.329** of the stock auxiliary norm, above the 0.02 floor. The conservative fitted-run projections are **79.8–100.4 seconds**, and peak reserved memory is **116 MiB**. All six pass the clock, causal and forward checks.

HiPerGator L4 job **53817031** completed. The [generated receipt](generated-v1.safe.json) has SHA-256 2ad230cf2eb4be21fd3f94224d75ddde8e295262757954515cf325596e4a01a8. [Frozen protocol](PROSPECTIVE_E360.md) · [Original full-strength result](../cross_block_normalization_test/README.md)
