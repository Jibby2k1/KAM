# Direction and length policy at lag 31

Use mean untempered development NLL in nats per next piece after the 31 continuation steps, averaging equally over the same 32 windows, eight prefix lengths and three intervention times within each fit. For each of the two scorers and each continuation rule F and M, write L_XY for the loss with weight source X and slot source Y. A positive contrast is a loss saving from the named change.

| Name | Expression |
|---|---|
| W_O | L_OO − L_VO |
| W_V | L_OV − L_VV |
| S_O | L_OO − L_OV |
| S_V | L_VO − L_VV |
| joint | L_OO − L_VV |
| interaction | S_V − S_O = W_V − W_O |

Test all six effects under F and M and their six paired **F minus M** differences. Adjust across 36 quantities in one family. Use 100,000 paired bootstrap draws from PCG64 seed 57173. Generate all six-start index draws first, then all four-order index draws, with replacement and int64 indices. Retain the full Cartesian product and the same draws across every effect. Percentile intervals use linear quantiles at .025/36 and 1−.025/36. Resolve a sign only if the adjusted interval excludes zero, at least five of six start margins and all four order margins agree strictly. Require both scorers to resolve the same sign for a shared direction.

**Primary direction question.** Does keeping V slots help given V weights under matched lengths? Require shared positive M S_V. The slot effect after matching ordinary length can arise through direction and its downstream consequences. A shared positive M S_O additionally supports a slot benefit without the changed initial model update. To describe a favorable effect of the initial matched direction under ordinary slots require shared positive M W_O. The interaction directly tests whether one starting factor changes the effect of the other.

**Primary magnitude question.** Does allowing the subsequent lengths to vary improve the effect of V slots at V weights? Require shared positive F−M S_V, and shared positive F S_V before calling it a contribution to an actual improvement. A positive F−M joint and positive F joint similarly support an overall benefit of the free-length policy for VV. Report adverse signs separately. No subtraction of significance or inference of equivalence from unresolved results. Both mechanisms may coexist.

F minus M is a policy intervention. Even with exact initial state and matched first proposals, changing length later changes gradients and hence directions. M fixes global adaptive norms only, excluding decay, probe and float32 error. These contrasts cannot identify pure mediation or an effect of an individual coordinate. Separate step, source, intervention-time, movement and cosine summaries are descriptive. Never pick a favorable intervention time or lag for the primary analysis. The entire design follows opened results. Intervals are conditional on the fixed starts/orders sampling scheme, data and procedure. No source transfer or lasting training benefit is established.
