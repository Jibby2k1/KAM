# E360 · Qualify a bounded normalization-gradient edit

E356's two full-magnitude cross-block edits were eligible on 1–4 of 48 generated updates per lane, below the 20% floor. Every observed fallback was an out-of-range common radial scaling. This study asks whether bounded perturbation removes that failure without sacrificing the original direction-separation requirement. It preserves the E356 stop.

## Intervention and exact scope

Use the same two archived encoder architectures, causal prefix ridge, normalized four-coordinate features, forward scalar and auxiliary losses, AdamW update, and cross-block output derivative as E356. Let g be the original auxiliary encoder gradient and v the encoder pullback of the exact concatenated cross-block output gradient. Compute the detached common strength

    a = min(1, norm(g) / (2 norm(v)))

for positive reference and cross norms. Use a = 1 if v = 0 and native fallback when the reference is unresolved. Apply raw output directions d − a c and d + a c, where d is the original raw cotangent and c is its cross-block part. In exact arithmetic, linearity gives g ± a v with norm between norm(g)/2 and 3 norm(g)/2. Both subsequent radial scales are therefore in [2/3,2]. The two corrected arms run at realized native auxiliary norm. Recompute and authenticate actual parameter vector norms under FP32. Require the original [0.25,4] radial guard, absolute/relative native-norm tolerances of 1e−12/2e−5 and the 2% minimum normalized directional separation. Exact collinearity can erase an edit after norm restoration, so it remains separately detectable. Keep registered fallback identical in both edited arms. Preserve exact same-state forward bits, nonparticipation of the ridge prior in the auxiliary, stock scalar autograd, and exact native optimizer gradient/model/state comparisons.

## Fresh qualification

Generate one new 720-episode tape using the frozen parent fit levels, source domain kam-e360-generated-only-v1, tape seed 360139 and common architecture initialization seed 360151. These seeds are distinct from the original fixed roles. Never reconstruct a closed held role. Match shapes 12×24 and run 12 warm and 48 registered updates. The three lanes per architecture use common generated input and initialization, with ordinary instruction and output-level finite-difference checks on CPU first. Each physical lane must meet ≥20% eligibility, its forward, causal and readback checks, no nonfinite or actual norm-mismatch events, reported useful edit strengths and a 400-second maximum projected 1,536-update application at the existing timing allowance. Total application limit remains 480 seconds and peak reserved memory ≤4 GiB. Record all six lane decisions on the same generated tape. The proof and arithmetic verify the new guard for exact norms, while finite-precision measurement supplies admission.

Run this stage once on a non-Bala L4. This protocol admits a fresh matched development fit only after a separate fixed comparison file and role checks. It opens no benchmark outcome, old weights or held role, and leaves the failed full-magnitude E356 study intact.
