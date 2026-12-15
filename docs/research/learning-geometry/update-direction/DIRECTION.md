# Why winning the current batch can fail on the next one

Take a gradient g on the 384 coefficients, a positive scale a, and an alternative update u of equal Euclidean length to ag. Subtract either vector from the parameters. We compare first-order decreases with the same starting point, common updates and common decay.

    g · (ag − u) = ‖ag − u‖² / (2a).

Expand the square and cancel the equal lengths. The gradient step wins on the current linearized objective, strictly unless the steps coincide. For a new gradient v from another batch,

    v · (ag − u) = ‖ag − u‖² / (2a) + (v − g) · (ag − u).

Only the component of gradient drift along the difference in steps affects that comparison. For example, g = (1,0), a = 1 and u = (0,1) give the gradient a lead of one. If v = (0,1), the drift contributes −2 and the alternative wins by one. The training-batch guarantee alone says nothing about transfer.

[Lean](proof/Direction.lean) · [Audit](proof/Direction.log). The three finite-dimensional statements use real numbers. They exclude finite-step curvature, floating point and later trajectory differences. This interpretation supplements the frozen tests without changing them.
