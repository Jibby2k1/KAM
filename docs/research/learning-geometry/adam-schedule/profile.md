# Predicting Adam's transient step lengths

Suppose the squared gradient on a coordinate stays constant and its first moment is shared between two Adam optimizers. Write b = 0.95 and a = 0.0196. Immediately before update e, shrink the edited second moment to a times the ordinary moment. Ignoring epsilon, after i further updates past e the ratio of edited to ordinary adaptive lengths in this idealization is

    g(i) = [1 − (1−a) b^(i+1) (1−b^(e−1)) / (1−b^(e+i))]^(-1/2).

The second moment before the intervention is proportional to 1−b^(e−1). The difference after i+1 identical gradient updates is its removed part times b^(i+1). The shared bias correction cancels. A constant input to both recurrences gives the formula. In the real experiment subsequent gradients can differ and each coordinate has its own history. This is an approximation to the observed global length ratio.

![Predicted and measured step lengths](profile.png)

We compared the native edited path FVV and ordinary path FOO at lags 1 through 31 in the [opened transplant experiment](transplant.md). Each of six scorer and intervention-time cells contains 24 paired training fits. The ordinary adaptive displacement excludes decoupled decay. At lag one the observed ratios averaged 3.92–4.09 compared with 2.72–2.94 predicted. At lag 31 the ranges were 1.06–1.10 and 1.09–1.11. The predicted schedule misses the size of the first jump.

The average within-fit root mean squared log error was 0.099–0.181 for the estimated shape, 0.340–0.365 for a constant equal-RMS multiplier, 0.540–0.562 for the reversed shape and 0.510–0.564 for unit scaling. These descriptive measurements recover features of a known trajectory. They say nothing about improved predictions.

The [online experiment](README.md) starts from fully ordinary memory and weights, uses multiplier one at e, and needs only the clock for i = 1 through 31. Reversal and constant controls match total squared multipliers. They need not match realized movement or compute exactly. The analytic policy was specified before this descriptive comparison. No coefficients were fitted to the archived curves.
