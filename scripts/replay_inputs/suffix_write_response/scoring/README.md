# E707 owner-local signed suffix scorer

The pure summary consumes only in-memory numeric arrays and the exact
technical attestation. The caller authenticates source, engineering,
physical stage and complete score custody before opening owner targets.
The scorer writes no files. Use the separately frozen physical prospect
and the same registered source cohort for all score arms.

## Numeric interface

| Input | Shape | Units or order |
| --- | --- | --- |
| targets | [128,2,2] int64 | family, world, local entity/payload ID |
| logits | [3,22,128,2,192] float32 | seed, arm, family, world, original 192 logits |
| geometry_ok | [3,128,2] bool | base label-free geometry qualification |
| runner_up | [3,128,2] int64 | fixed local payload runner-up at the refit recipient |
| gradient_valid | [3,128,2] bool | projected gradient direction exists and passed technical checks |
| realized_post_ov_norm | [3,10,128,2,2] float64 | seed, direction, family, world, minus/plus |
| direction_ok | [3,10,128,2] bool | signed per-direction physical geometry from an authenticated receipt |

The arms are refit, independent native, then minus/plus for radial,
projected gradient, and probes 0 through 7. Seed order is 791513, 791543,
791553. Inputs are little endian. The reducer rechecks native equality
to the positive restoration bitwise across all original logits, and
rechecks the fixed runner-up by its canonical local ordinal. The fixed
runner-up is held for the smooth contrast. The strongest non-target
logit is recomputed separately at every endpoint.

## Interpretation

Each direction has a represented central odd response and an even chord
relative to the refit recipient. The negative and positive responses
reconstruct as even minus odd and even plus odd. The represented physical
midpoint is allowed to differ slightly from refit. The even chord about
refit then adds the score change from refit to the represented midpoint
to the symmetric chord about that midpoint. Treat physical even terms as
finite descriptive quantities. Fixed probes cover only their prescribed
directions. Cross-effects outside those axes are left open.

The gradient branch has deliberate label access. The registered geometry
is independent of score outcomes and the primary denominator also
requires a valid gradient direction and matched signed rendering. The
label-free radial denominator and the incidence of zero or unavailable
gradient directions remain visible. The two signed physical radii are
compared with the realised positive radial norm. A failed match prevents
that direction from contributing to the paired population. The engineering
base is the E703 forward KL floor of 0.001 nats and realised post-OV native
restoration at least 1% of commissioning stock RMS. The label-free radial
cohort and gradient-defined/signed-rendering attrition are reported
separately. A physically invalid gradient/probe pair scores exact refit at
both signs, with both realised norms zero. For an invalid radial pair,
the minus arm scores exact refit and the plus arm always remains the
independently verified native row. Full-roster metrics include this
prespecified fallback policy.

The primary contrasts compare the radial and projected-gradient
odd responses and their within-view difference. Family pooling averages
both worlds, then each eligible seed-specific family set, then the three
seed means equally. A shared multinomial full-roster bootstrap uses 20,000
draws from PCG64 seed 707119. All primary comparisons reuse the same
draws. Zero denominators prevent inferential scoring. The three intervals
use the exact discrete empirical quantile rule at 1/120 and 119/120.

At least 48 matched both-world families per seed are required. Lower
bounds above +0.10 for projected-gradient odd and its difference from
radial odd support the label-assisted finite-response headroom result.
An upper endpoint below that practical floor excludes the component.
A radial interval wholly inside ±0.10 supports a small signed radial
response on the matched population. This probes what the same frozen
suffix can transmit after a chosen edit.

## Generated checks

Run the independent full-roster fixture from this directory with the
environment's Python 3.11+ and NumPy. The fixture covers exact shared
bootstrap CDF endpoints, strongest-rival switches, a one-signed-endpoint
dose failure, a sparse defined-gradient cohort, and strict practical
thresholds.
