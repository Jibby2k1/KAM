# Follow the radial and tangent edits through training

Fifty HPG L4 runs cross five paired initialization seeds, two architectures and five policies at 1,536 updates. The native controls reproduce all four checked checkpoint ages, causal scores and final probes. The full and partial edits share the full arm's stock auxiliary-gradient norm restoration scale at each current state. Scale-only applies that multiplier to the stock direction. All edited trajectories exceed the registered 20% engagement floor. The minima are 64.78% for K4 and 65.95% for widened dot. [Prospective and custody](stage-v1/PROSPECTIVE_E376.md) · [Matched development aggregate](development-v1.safe.json)

| Late causal normalized MSE | K4 bank | Widened dot |
| --- | ---: | ---: |
| Native | 0.652 | 0.707 |
| Scale-only | 0.833 | 0.781 |
| Tangent decrease | 0.889 | 0.857 |
| Radial decrease | 1.052 | 1.050 |
| Full decrease | 1.013 | 1.035 |

| Matched contrast | K4 mean [95% interval] | Widened dot mean [95% interval] |
| --- | ---: | ---: |
| Full decrease minus native | +0.362 [0.321, 0.404] | +0.328 [0.292, 0.365] |
| Radial added to scale-only | +0.219 [0.192, 0.248] | +0.269 [0.241, 0.300] |
| Radial added to tangent | +0.124 [0.107, 0.143] | +0.178 [0.153, 0.204] |
| Tangent added to scale-only | +0.056 [0.043, 0.069] | +0.077 [0.054, 0.100] |
| Tangent added to radial | −0.039 [−0.049, −0.029] | −0.015 [−0.020, −0.009] |
| Radial × tangent interaction | −0.095 [−0.114, −0.076] | −0.091 [−0.113, −0.070] |

The full treatment reproduces harmful learning in both architectures. Including the radial edit clears both registered harm contrasts in the same four K4 seeds and all five widened-dot seeds. The complementary tangent-only effect fails the registered ±0.05 equivalence requirement. Neither exclusive mechanism passes. The tangent addition changes sign when the radial edit is present. The scale-only policy also increases error. The estimates compare dynamic policies over separate trajectories. Fixed-state mediation requires a different design.

The L4 array 53821584 and CPU reducer 53822351 completed. The reducer verifies all 50 terminal files before reading development score arrays, co-resamples 384 whole episodes and 192 whole probe groups, and conditions on five fixed training seeds. Original held roles stay closed. [Reducer and independent generated fixtures](reducer-v1/HANDOFF_REDUCER_E376.md) · [Matched one-step readback](../normalization_radial_tangent_readback/README.md) · [Local geometric proof](../normalization_radial_tangent_lean/README.md)
