# E384 · Physical latency and numeric fidelity of staged DREAM scoring

Seven frozen readers replayed all **2,040** DREAM dialogue questions on HPG RTX PRO 6000, including questions used to fit or calibrate the separate answer-order policy. The policy stages ready-token scoring within eight windows and keeps running until its previously fixed arithmetic rule settles. Both staged and full lanes use fixed B8 and the same causal reader. The timed boundary includes batch preparation, synchronized model scoring and the early-stop update. It excludes corpus ingestion, request arrival, process startup and response transport.

| Paired median saving | Measured value |
| --- | ---: |
| Total ready-window wall time | **40.14%** |
| p95 ready-window time | **40.27%** |
| Model batch time | **40.15%** |
| Actual forwards and physical slots | **40.62%** |
| Logical active layouts | **43.12%** |

The exact fidelity condition failed in all seven cells. The six-layout baseline with the new window grouping disagreed with **333 of 85,680** archived logit triplets while preserving all **14,280** full pooled winners. The staged lane changed **50 of 48,783** measured triplets relative to its paired windowed baseline and **194** relative to the archive. Two of **14,280** staged winner-and-stop actions differed from the archived policy replay. Three staged winners differ from the contemporaneous full winner, matching the count from the archived policy-versus-full comparison on this workload. Workload roles differ from the [held policy accuracy comparison](../dream_parity_stopping_replay/README.md).

The preregistered timing condition passes with a positive paired wall-time saving for every reader. Joint timing and exact fidelity fail. The result is a measured systems speedup with residual numeric drift on this schedule. [Aggregate and resource receipts](aggregate.safe.json) · [Prospective protocol](stage-v1/PROSPECTIVE_E384.md) · [Generated exact integer front end](policy-v1/HANDOFF_POLICY_E384.md)
