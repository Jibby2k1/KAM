# Run the matched-dose source geometry check

The owner stage uses the exact original 16-article engineering materialization and the same native Llama checkpoints. Run only on the registered non-Bala RTX precision. The native launcher never accesses the 96-article confirmation material or any per-article scores. It authenticates the completed crossed **aggregate** as scientific authority. [Frozen geometry and gate](PROTOCOL.md) · [Boundary checks](CAPTURE.md) · [Deterministic dose matching](DOSE_MATCHING.md) · [Aggregate schema](REDUCER.md)

Verify the files listed in the committed SOURCE.sha256. The manifest's own SHA-256 is **c6808f5ef45db3165b0a009e41f8faef3a5829bd8f0fda619a6268b0695c94ac**. The registered host paths are in the wrapper. Use a separate protected results and log directory. The three generated suites exercise the BF16 grid, width-specific three-fit rule and exact two-host capture with the original prompt shape. They ran successfully in the production HiPerGator environment before GPU submission.

Use a Slurm GPU array over indices **0, 1, 2** for seeds **731201, 731211, 731221**, with one RTX PRO 6000 per task. Pass the actual stage hash to the batch wrapper's capture phase. Reserve the fixed engineering source and each checkpoint in its original role. The code runs four ordinary checkpoint states per seed and stops after the expected layer in two stock worlds for each article. The cases are kept in the original order. No candidate is issued into a model. Temporary activation rows stay in memory.

Capture writes execution.safe.json, geometry.safe.json and geometry.private.json atomically under each dose-seed-SEED directory. Verify each exact displayed array child in accounting and record its unique raw job ID. Require completed with exit 0:0, one GPU and the registered partition. Check owner permissions and use the separately logged execution receipt digest. Independently check both geometry digests against the execution receipt using a hash-only operation at the private path. Keep the private file on HiPerGator.

Pass the grade phase and stage hash to the CPU wrapper, followed by exactly five fields per seed in this order.

    SEED RAW_GPU_JOB EXECUTION_SHA PRIVATE_GEOMETRY_SHA SAFE_GEOMETRY_SHA

Use one standalone CPU job on hpg-default. The final dose-engineering-JOB.safe.json contains complete-graph intersections with explicit overall and per-width gates. Its execution digest is printed after publication. Match terminal accounting, the exact result name and the recorded digest, then collect the aggregate only. A run that reaches the reduction with inadequate native feasibility will still produce a valid scientific receipt. A technical stop remains a distinct failed run. Retrying technical failures retains the original membership and decisions.
