# Can an orthogonal change of coordinates rescue layer-one state insertion?

The earlier direct swaps on these PNNL reports motivate a specific explanation. The donor may encode useful information in different coordinates from those expected by the recipient. Test one global orthogonal map per matched pair. Success would show that a development-fitted change of coordinates makes the states more usable here. Failure leaves nonlinear mismatch, context-dependent alignment and downstream adaptation unresolved. The panel is already open. Require independent source replication for any transfer claim.

## Freeze the map and controls

Use the same 96 matched CC and CS pairs as xpiecepatch-v1. Six starts 50111–50116 cross four orders, widths 192 and 384, and dot and radial scoring. Only the second layer differs in permission to use signed weights during training. Clamp both layers at inference, freeze each recipient's original clamp temperature and use all 150 positions in each of the same 1,024 PNNL windows. Keep the recipient's flag and all downstream operations intact. Replace the entire first-layer output before the flag, always using donor states from the corresponding causal prefix.

Stack first-layer outputs for CC and CS as row matrices X and Y on the first 512 development windows, retaining all 150 positions. Minimize ‖XQ − Y‖² over orthogonal Q. The two norm terms are constant, leaving maximization of tr(QᵀXᵀY). For XᵀY = UΣVᵀ the maximum is the sum of singular values, attained by Q = UVᵀ. Use uncentered float64 calculations with reflections permitted, no tuning, target labels, scaling or regularization. Stop on nonfinite entries or smallest singular value ≤ width × float64 machine epsilon × largest singular value for either fit. Map CC donors into CS by Q and CS donors into CC by Qᵀ. Return to the network precision after multiplication.

Compare own states, identity donor, aligned donor and sham donor. For the sham, permute whole CS development windows before fitting, preserving within-window positions. Use the first fixed-point-free permutation of 512 from PCG64(50817) for every fit. Use corresponding prefixes at evaluation even for this sham. It controls for learning positional or marginal structure. No matched state pairs from the second 512 development windows enter either fit. Report per-coordinate mean squared error on those windows in float64 for identity, aligned and sham, descriptively. These windows were also available to temperature calibration.

Require verified traces, epoch schedules and development diagnostics matching the original fits exactly. Check archived own and identity metrics per document and independently by cell within 1e−10 absolute tolerance. Stop if checks fail. No transforms selected on reports, no exclusions and no revised sham after inspection.

## Estimands and decisions

For each width and scorer compute the following differences in calibrated NLL (nats per target) and natural log rank. C and S denote CC and CS recipients. Subscripts O, I, A and H denote own, identity donor, aligned donor and sham donor, respectively. A positive insertion means CC improves. A positive removal means CS deteriorates when it receives CC states.

| Label | Difference |
|---|---|
| total | C_O − S_O |
| direct-insertion | C_O − C_I |
| direct-removal | S_I − S_O |
| insertion | C_O − C_A |
| removal | S_A − S_O |
| cc-identity | C_I − C_A |
| cs-identity | S_I − S_A |
| cc-sham | C_H − C_A |
| cs-sham | S_H − S_A |

Also test 384 minus 192 for insertion, removal, cc-identity and cs-identity per scorer and metric. In particular the cc-identity interaction estimates the extra gain attributable to alignment at larger width. An insertion difference alone could also reflect a width difference in direct compatibility.

Use 50,000 common paired Cartesian bootstrap draws. Draw int64 indices with PCG64(50877) first for all starts, then orders, then documents, with replacement. Use every combination of the three sampled lists with multiplicity. Use two-sided linear percentile bounds at 0.025/88 and 1−0.025/88 across 72 within-width tests and 16 width comparisons. Each document has equal weight. Intervals condition on the development sample and the single sham permutation.

A positive effect requires strictly positive adjusted lower bounds on both metrics, positive means for both in every order and at least five common starts, and mean NLL effect ≥0.001. Reverse signs and use upper bounds for negative. Otherwise unresolved. Apply this rule to width differences too.

* Improved transfer requires positive insertion, cc-identity and cc-sham within the same width and scorer. Successful insertion of a signed-training advantage additionally requires positive total. A demonstrated rescue at a given width requires successful insertion plus negative direct-insertion.
* A width-specific rescue of the wider model requires demonstrated rescue at 384 and a positive width interaction for cc-identity. Claim larger absolute insertion only with a positive insertion interaction.
* Reciprocal portability requires successful insertion and positive removal. Report both reciprocal control comparisons and width differences regardless. Harm on both swaps can signal incompatibility and cannot establish useful transfer.
* Require both scorers at each width for shared conclusions and both widths for a general result across these settings. Development MSE improvement alone cannot qualify a predictive result. No inference of mediation fractions, scaling laws or equal compute across widths.
