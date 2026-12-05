# Recover exact owner-only permissions for the propagation array

Initial Slurm array **54270946** reached the wrapper's permission guard. Tasks 0 and 1, raw jobs **54271058** and **54271059**, stopped in **1s** with empty output before the first generated fixture. Task 2 was still pending with no outputs when it was cancelled for the exact restart.

The four new stage and output directories inherited set-group-ID, yielding **2700**. The wrapper requires **0700**. Clearing the inherited group-ID bit on those four directories restored 0700. The new array **54271371** uses the same frozen scorer, source artifacts, job plan, native account, and GPU class. The original scheduler receipts remain available. [Exact native execution](EXECUTION.md)

The separate owner CPU wrapper verifies its own checksum and all inherited manifests. The registered recovery invocation binds the complete restarted array and consumes the protected scores in owner custody before it authenticates and opens the new orientation. [Grade protocol](owner_grade/EXECUTION.md) · [CPU wrapper](owner_grade/grade_propagation.sbatch)
