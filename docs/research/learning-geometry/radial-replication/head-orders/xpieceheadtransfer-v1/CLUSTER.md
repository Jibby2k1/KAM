# Resampling the CORDIS head transfer panel

The target is the mean effect per project, with equal weight on each of the 1,024 projects. A master funding call is the smallest unit resampled. The 166 observed calls contain 2–20 projects each. The frozen order pairs adjacent projects within the same call, so both directions of an exchange stay together. Selection, pairing, and training inputs are held fixed. Dependence across calls through shared organizations, timing or topics may remain.

Pass either 136 × 6 × 4 × 512 paired contrasts or 112 × 6 × 4 × 1,024 individual contrasts to `cluster.resample(delta, n=50000, chunk=512)`. The leading axes index tests, starts and orders. Each pair mean contributes twice its value to the call sum. For both families, use the same work count per call from the checksum-verified `intake/fresh-group.npy`.

Each invocation restarts PCG64(51777). Draw independent int64 indices with replacement in row-major order, all starts (50,000 × 6), all orders (50,000 × 4) and then all master calls (50,000 × 166). Each draw uses every combination of sampled starts, orders and calls with multiplicity. If call g has n_g works and its sampled multiplicity is m_g, sum the sampled per-fit call totals and divide by 24 × Σ_g m_g n_g. The denominator therefore varies across draws. There is no within-call resampling. Point estimates remain ordinary full-sample means. The function returns draws × tests. Use the same n in both families so row indices correspond. The caller applies the single 248-test correction.

`cluster.sensitivity(delta)` returns tests × 166. Column g is the mean after omitting every work in call g and renormalizing by the remaining project count. Leave-one-call-out checks are descriptive. Agreement across omissions cannot establish population transfer.

Run `python -B cluster.py --self-test` to compare against direct sampling of project lists under the frozen metadata and synthetic outcomes. The fixture checks both dimensions, shared draws, pairing, variable denominators and every omitted-call estimate.
