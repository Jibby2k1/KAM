# Why alignment and movement both matter

For an observed word y, let p be the self forecast and q a changed forecast on the same support. Set δ = log q − log p. The gain in log score is

    log q(y) − log p(y) = (e_y − p) · δ − KL(p || q).

Indeed p · δ = −KL(p || q), and e_y selects the observed word. Any row constant cancels in the alignment term, so exact softmax logits can replace log probabilities there. The implementation uses logs of the actual float32 softmax forecasts renormalized in double precision, preserving the original scoring rule. KL is nonnegative. Negative alignment means the change already points away from the observed outcome in this first-order score, even before paying for movement.

Apply this separately to the group masses and to the normalized probabilities **inside the realized group**. The two gains sum to the token gain by factorization. Their KL terms need not sum to token KL on one observation. The KL chain rule instead averages conditional KL over groups with weights p(group). The same distinction applies to alignment. Neither decomposition assigns causality to individual training parameters.
