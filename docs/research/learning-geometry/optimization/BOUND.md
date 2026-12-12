# Finite-step log loss

For one context let p = softmax(z), target law t, and h the actual logit change. Cross entropy L(s) along z+s h has derivative (p_s−t)·h, since the derivative of log-sum-exp is the softmax. Differentiating p_s gives p_s times the centered h componentwise. Thus L″(s) is the variance of h under p_s and L‴(s) its third central moment (the derivative of the center contributes zero by centering). With R = max h − min h each centered value has magnitude at most R. Taylor's theorem therefore gives

|L(1) − L(0) − (p−t)·h − Var_p(h)/2| ≤ R³/6.

Exactly, L(1) − L(0) = (p−t)·h + KL(p || p₁), by substituting log p₁ = log p + h − log E_p exp(h). Average the bound over contexts using mean R³, then check both formulas separately on every held step. Excess cross entropy over teacher entropy equals KL(t || p). All quantities here are in nats.

For linear query scores h = Xδ, the averaged variance is δᵀFδ, F the mean model-weighted key-feature covariance. Minimizing the linear loss change under a fixed positive quadratic budget in F+λI yields −(F+λI)⁻¹g up to scale by Cauchy–Schwarz. Rescaling to actual forward KL is well-defined for a nonconstant direction since its derivative along the ray starts at zero and its second derivative is positive variance. This argument is local and gives no ordering for held loss or noisy gradients.

For the separate gate replay the target gain is log(1+b a) with a = r(h c/q−h) and q=(1−h)p+h c for native p, copy c and slope gate h. Its second derivative is −a²/(1+b a)². This proves the monotone derivative used in bisection. The gate bounds hold because |b r|≤1.
