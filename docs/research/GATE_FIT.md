# Fitting the four gates

This experiment separates the effect of changing the total probability of a remembered word from the effect of changing which remembered word receives it. A refitted gate can learn to work around some restrictions that a clamp applied after fitting cannot. These estimates condition on the fixed decoder, support and conditional readers, including the existing six-weight tilt.

## Frozen specification

Use each age-128 checkpoint separately. The driver assigns the original 128 fit and 64 calibration web hosts with globally unique integer IDs and checks the held sources separately. Fit only rows with both support classes. Fit, calibration and evaluation roles remain disjoint. The first two roles define every number used at deployment.

For an observed word $y$, let $p$ be its native probability, $b$ the native probability of the remembered set, $a_0$ the direct edited copy share and $s=b+(1-b)a_0$ the stock remembered mass. Write $h$ and $k$ for the frozen probabilities of $y$ conditional on the inside and outside of memory, each zero off its class. Write $c$ for its share of normalized edited copy weights, also zero outside. For each row and arm define a gate $g=\sigma(t)$ with $t=o+X\beta$, and compute the entire target probability $u=(1-g)L+gU$.

| Arm | Offset $o$ | $L$ | $U$ | Predicted remembered mass |
|---|---:|---:|---:|---:|
| free | $\operatorname{logit}(s)$ | $k$ | $h$ | $g$ |
| lower | $\operatorname{logit}(a_0)$ | $bh+(1-b)k$ | $h$ | $b+(1-b)g$ |
| convex | $\operatorname{logit}(a_0)$ | $p$ | $h$ | $b+(1-b)g$ |
| raw | $\operatorname{logit}(a_0)$ | $p$ | $c$ | $b+(1-b)g$ |

All gates start with identical event mass at zero. The free and lower heads then reproduce combined. The raw gate reproduces stock. The convex head instead interpolates the native probabilities with the tilted conditional, as required by its definition. On empty or universal support the event is deterministic. Free and lower then use the available frozen conditional, while convex and raw keep stock. The input checks require an interior copy share on eligible rows. Floating point complements use the separately summed outside probabilities through the corresponding negative log odds.

The design is the archived 14-column geometry design. Keep an intercept and standardize the remaining 13 columns with eligible fit means and population standard deviations floored at $10^{-6}$. Use the stock log odds, six positive-part hinges at $-3,-1.5,-0.5,0.5,1.5,3$, and the six prefix descriptors in the archived order. The six additional hinge statistics retained for legacy comparison never enter the design. The predictor consumes labels and target probabilities only in tape validation and scoring. Prefix mass depends solely on prefix inputs.

## Objective and checks

Every arm minimizes mean negative log token probability on eligible fit rows plus $10^{-4}\lVert\beta\rVert_2^2$, including the intercept. In particular, convex and raw must learn from the probability of the actual word. An event label alone cannot distinguish a likely copy from a likely native word within memory.

With $r=gU/u$, the row derivatives of negative log probability are

$$
\ell'(t)=g-r,\qquad
\ell''(t)=g(1-g)-r(1-r).
$$

This follows by differentiating $\log(1+e^t)-\log(L+Ue^t)$. A zero endpoint gives exactly $r=0$ or $1$. The negative posterior variance term can make the Hessian indefinite. The solver uses the full analytic Hessian in float64. With smallest eigenvalue at most $10^{-8}$ it substitutes absolute spectral magnitudes floored at $10^{-4}$ in the search direction. An Armijo test with coefficient $10^{-4}$, additive tolerance $10^{-14}$ and up to 39 step halvings guards each update.

Start at intercepts $0,-1,1,-3,3$ with other coefficients zero. Require each run to finish within 120 updates with penalized mean gradient infinity norm at most $10^{-10}$ and minimum Hessian eigenvalue at least $-10^{-8}$. A failure blocks the fit. Take the first start within $10^{-13}$ of the smallest converged penalized fit objective. These checks certify local numerical stationarity only.

As in the previous geometry fit, train on the smooth unclipped logit. Deploy with $o+\lambda\operatorname{clip}(X\beta,-8,8)$, choosing the first minimum unpenalized token loss on eligible calibration rows over $\lambda=0,0.25,0.5,0.75,1$. Report fit and calibration clipping counts. Serialize the result before scoring the other roles. Include every target in reported token loss.

## Interface and verification

Use NumPy and SciPy with one BLAS thread. The [CPU examples](gate_example/README.md) import matched_gate as fit. Each tape supplies one-dimensional arrays named `z, s, b, a0, p, h, k, copy, stock, valid, hit, host` and a six-column matrix `x`. The `host` field is required only at fitting and must be globally comparable. Ineligible rows use finite placeholder log odds and their directly measured stock mass.

* `fit.train(fit_rows, cal_rows)` returns JSON-compatible statistics, coefficients, calibration risks, convergence diagnostics and role counts.
* `fit.predict(rows, params)` returns a dictionary for native, stock, combined, free, lower, convex and raw. Each entry contains arrays `mass` and `prob`.
* `fit.replay(rows, legacy_params)` returns the archived geometry forecast in the same two-array format.
* `python -B test_fit.py` exercises synthetic four-word tapes, derivative checks, all 20 convergences, role separation, zero offsets, swapped targets, deterministic support boundaries, serialized forecast selection and the fixed support boundaries.

A separate generated-tape check with 109,449 fit and 57,173 calibration observations ran the 20 optimizations in 2.21 seconds on the local CPU. The maximum absolute coefficient difference against the original geometry solver was $5.07\times10^{-15}$. This checks implementation agreement on synthetic inputs. Real-panel score reproduction must be checked independently by the driver.
