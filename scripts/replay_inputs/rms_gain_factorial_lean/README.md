# E054 · Decompose the interaction around final RMS normalization

For a fixed hidden coordinate let each of the four views have an input state and an inverse-RMS gain. A learned channel weight is fixed across the views and can be absorbed into the gains. The symmetric edit removes the raw signed interaction while preserving the other three factorial coefficients.

If normalization reuses the four original gains, the remaining interaction equals the original normalized interaction minus the mean original gain times the raw input interaction. Recomputing the gains adds the signed interaction of the edited states multiplied by the four gain changes. A late projection applied after normalization removes the normalized interaction directly in exact arithmetic. A fixed linear readout then commutes with that signed contrast.

A common gain commutes with the edit. Conversely, three additive probes suffice to show that every projected input stays additive under viewwise scaling exactly when the four gains agree. Actual scalar RMS normalization with zero epsilon can turn the additive nonzero quartet (−1, 1, 1, 3) into (−1, 1, 1, 1) with coefficient −½. The formula allows arbitrary gains and applies coordinatewise. The scalar witness demonstrates one special case. Rounded GPU arithmetic has its own fidelity measurements.

Lean verifies seven statements. The exact-rational fixture independently rechecks 256 gain schedules and 10,625 decompositions. The package includes E052's exact four-view edit as a dependency.

```sh
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake python3.11
```
