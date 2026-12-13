# When is one starting weight optimal?

For one realized suffix let $a,c>0$ denote its likelihoods under the odds and centered predictors. Give the centered predictor initial probability $w$. Updating after each observation assigns the suffix likelihood $m(w)=(1-w)a+wc$. Its gain over the odds predictor is $g(w)=\log m(w)-\log a$.

The log inequality $\log x\le x-1$ applied to $m(v)/m(w)$ gives

$$
g(v)-g(w)\le (v-w)\frac{c-a}{m(w)}.
$$

The bound is strict when both the weights and the expert likelihoods differ. Taking weighted sums preserves concavity. A finite expected gain is strictly concave if any positive-weight outcome distinguishes the experts.

## Read the slope from the posterior

After seeing the suffix, the centered predictor’s weight is $r=wc/m(w)$. Subtracting the initial weight gives

$$
r-w=w(1-w)\frac{c-a}{m(w)}.
$$

If the mean final weight over documents equals the common starting weight $0<w<1$, the slopes sum to zero. The tangent bound then rules out improvement by any other constant prior, endpoints included. For example, two equally weighted documents with likelihood ratios 4 and 1/4 produce posterior weights 0.8 and 0.2 from 0.5. The average returns to 0.5, proving that 0.5 is optimal for this pair. At either endpoint the shift always vanishes, so that check requires an interior prior.

[TrustGeometry.lean](TrustGeometry.lean) proves these identities and inequalities in real arithmetic. The [audit](geometry.log) covers six statements with warnings treated as errors. The guarantee concerns the probability coordinate. A learned logit can have changing curvature, and solving the constant fit leaves prediction on new documents open.
