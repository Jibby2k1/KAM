# Registered comparison (public excerpt)

## Add one model and remove its new direction

Replay the [six starts by four orders](../training-order/PLAN.md) at step 2,048. Each cell has a new independent anchor dot model D, with seed 49401–49406 in row order. Its candidates X are the original paired dot and radial models, identical to each other at initialization. Keep ordinary training, matched order, development temperatures and doubled-escape two-token counts C. For each anchor fit a single neural share a by minimizing development NLL on B = (1 − a)C + aD. Freeze a for both candidates. Score Pₓ = (1 − a)C + a(D + X)/2. A duplicate X = D must recover B. A zero share means zero improvement, with no refit on test.

For each prefix project Pₓ back onto the segment joining C to D using the categorical Fisher metric at B. With v = D − C and ⟨u,w⟩ = Σᵢ uᵢwᵢ/Bᵢ, take

    t = clip(⟨Pₓ − C,v⟩ / ⟨v,v⟩, 0, 1)
    Qₓ = C + t v

Use t = 0 for identical endpoints. Compute in double on the full vocabulary before reading the target. Check positive mass, normalization, idempotence, zero inner product of the residual with v for interior solutions, and the correct one-sided inequalities at boundaries. Qₓ retains the candidate’s prefix-specific reweighting. Restoring Pₓ − Qₓ must reproduce Pₓ. Show clipped fractions and a scatter of squared residual norm against mean log saving by development-defined norm bins. A large residual can predict badly.

## Decision

Measure gₓ = mean log(Pₓ(y)/Qₓ(y)) in nats per target. This is exactly the part left after subtracting the log saving from B to Qₓ. Require radial’s full mixture to beat C, B and the matched two-dot mixture, g_radial > 0, and g_radial − g_dot > 0. Use both fixed grant and equal-city panels, 10 simultaneous two-sided Bonferroni 95% intervals from 200,000 paired crossed draws over start pairs and orders, PCG64 49411. Require every lower bound positive and favorable mean signs for all orders and at least five common start pairs. Keep endpoint scores, losses on rare targets and the one-token count version descriptive. Freeze before execution.
