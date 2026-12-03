# Surviving a direct cut does not identify unmasked relay dependence

E557 proves exact causal reachability and cut locality. Its course example shows that a surviving path can carry the source, and a dropped key can change normalization. E562 and E573 compare no cut, complete source-exit cuts, final-row direct cuts, and matched near/far shams. The new result asks whether even *all seven exact output functions* determine how much a relay contributes while the original mask stays in place. They do not in the permitted deterministic cell class.

## Two-layer construction

Use five ordered rows for the far sham, near sham, source, relay, and sink. The causal mask keeps all eligible self reads. The full arms remove the relevant source or sham column for recipients after the original source. The direct arms remove that column only from the sink, at both layers. All three full variants have equal retained counts at each recipient, as do all three direct variants.

Use genuine equal-logit softmax at each read. The source value is $(s,0,1)$ and the two sham values and sink value are zero. At the earlier relay, divide the mean source coordinate by the mean presence marker, with zero at absence. The resulting relay value is $(0,s,0)$ when the source survives there, and zero under full active. A later uniform sink read returns the three coordinates $(u,v,h)$ for direct value, relay value, and original source marker. The same deterministic readout is used for every arm of a given model:

$$
F_\theta(u,v,h)=3v+15\theta h(u-v).
$$

The marker is a fixed component of the source value. It enters by ordinary attention. The readout receives neither an intervention tag nor a label.

| Arm | Exact sink score for every $\theta$ |
| --- | ---: |
| No cut | $3s/5$ |
| Full active | $0$ |
| Direct active | $3s/4$ |
| Four near/far shams | $3s/4$ |

On no cut and the shams, $u=v$. On the active cuts, $h=0$. The term carrying $\theta$ vanishes in every observed arm for every real source value. The full exit cut erases the world contrast, and the direct cut leaves a nonzero relay contrast whenever the two source values differ. Mapping the scalar into one logit alongside fixed other logits gives identical complete observed output rows for all models in the family. The independently generated fixture uses three output coordinates and verifies these rows directly.

## Sharp limit

With the no-cut masks, the same keys and fixed direct state retained, replace only the amount $r$ in the relay value coordinate. The result is exactly

$$
F_\theta=\frac35\,[\theta s+(1-\theta)r].
$$

For $\theta=0$ a neutral replacement erases the unmasked source effect. For $\theta=1$ the unmasked score ignores every possible relay replacement. For $\theta=2$ the replacement reverses the sign of the controlled relay contribution relative to $\theta=0$. More generally, for $s\ne r$, a suitable real $\theta$ realizes any signed contrast $3(1-\theta)(s-r)/5$ while preserving all seven observed score functions. Both absolute observations and their aggregate contrasts are insufficient to identify even this fixed-mask controlled effect.

The direct-cut survivor still proves effective indirect dependence under the declared masked computation and the usual graph assumptions. The example uses the absence of a direct value to change how existing channels combine. The no-path guarantee still holds. The exact, finite artificial cell uses a ratio and a polynomial readout. Its scope is the abstract row-local model class. Llama, finite-precision behavior, and individual empirical heads require separate evidence. Measuring the constructed contrast would require an additional content intervention at a nominated relay with the unmasked attention denominator and all other inputs held fixed.

## Replay

[RelayInterventionIdentifiability.lean](RelayInterventionIdentifiability.lean) checks the exact masks, uniform coefficient, all-seven equality, and the arbitrary-contrast construction. The exact [E557 dependency](LayerwiseCausalSupport.lean) is compiled without recounting its theorems. The independent [rational fixture](fixture_relay_identifiability.py) checks 294 complete model/arm/world output rows and 168 fixed-mask replacements, as well as the graph and arbitrary-contrast cases.

Use Lean 4.23.0, built Mathlib commit 37df177aaa770670452312393d4e84aaad56e7b6, and Python 3.9 or newer.

    ./check.sh /path/to/mathlib /path/to/lean/bin/lean python3
