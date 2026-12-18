# When does an extra bend help?

[Move the knot](https://www.raulv.dev/KAM/attention-splines.html) · [Previous study](README.md) · [Scorecard](../../BENCHMARKS.md)

One adjustable bend can recover at most **97/169** of the squared useful direction in a particular four-key attention row. Two can recover all of it, even though the second bend contributes nothing by itself. There are two important limits to this statement. The best weights in the example use the correct answer. A real head has to choose the weights before it knows that answer.

![One bend, two bends and the effect of bringing scores closer together](spline.svg)

## The four-key result

Use scores $z=(0,1,2,3)\log 2$, probabilities $p=(1,2,4,8)/15$, and a gradient of the downstream target log probability with respect to the probabilities $u=(1,-1,1/4,0)$. Let $P$ remove the constant and score components in the inner product $\langle a,b\rangle_p=\sum_i p_i a_i b_i$. This leaves $r=Pu=u$ and $\|r\|_p^2=13/60$. In units $t=z/\log 2$, let $g_c=P(t-c)_+$, where $(x)_+=\max(x,0)$.

| Available directions | Fraction of squared neutral sensitivity |
|---|---:|
| Mean knot at $34/15$ | 0 |
| Knot at 2 | 0 |
| Knot at 1 | $97/169$ |
| Best one knot, anywhere on the real line | $97/169$ |
| Knots at 1 and 2 | 1 |
| Mean knot and knot at 1 | 1 |

The unprojected piecewise-linear interpolant has slopes $-2,5/4,-1/4$. Taking their successive differences gives the two coefficients. Exactly,

$$
r=\frac{13}{4}g_1-\frac32 g_2
=\frac{13}{4}g_1-\frac{45}{22}g_{34/15}.
$$

Although $\langle r,g_2\rangle_p=0$, the two directions have squared correlation $72/169$. Subtracting the part of $g_1$ along $g_2$ removes precisely the wasted component. Ranking candidate features only by their individual response would discard a necessary correction. The mean-knot equality follows from $g_{34/15}=(11/15)g_2$ on these four scores. Coefficients shown here are for scores expressed in units of $\log 2$.

**Why no better single location exists.** Put $b=(52,-28,-11,6)$. A convex curve sampled at the four equally spaced scores has nonnegative second differences. Removing an affine term preserves both differences. For any such vector $v$, the first difference of slopes gives $\langle u,v\rangle_p=(v_0-2v_1+v_2)/15\ge0$. The second gives

$$
\langle b,v\rangle_p-52\langle u,v\rangle_p
=\frac{48}{15}(v_1-2v_2+v_3)\ge0.
$$

By Cauchy–Schwarz and $\|b\|_p^2=5044/15$, the squared cosine with $u$ is at most $97/169$. The knot at 1 attains this because $g_1=b/97$. Squaring allows either coefficient sign. A zero direction captures zero by convention. Lean proves the bound for every real knot and its attainment, independently of the plotted sweep.

## What extends to arbitrary rows

Consider $n\ge2$ strictly ordered real score levels $z_0<\cdots<z_{n-1}$ with arbitrary finite utilities $u_j$. Keys tied at a score must have equal utility for this construction. Define $m_j=(u_{j+1}-u_j)/(z_{j+1}-z_j)$. Then

$$
F(t)=u_0+m_0(t-z_0)+\sum_{j=1}^{n-2}(m_j-m_{j-1})(t-z_j)_+.
$$

Each added hinge changes the slope to the next secant slope while leaving all earlier values intact. Thus $F(z_j)=u_j$. The projection $P$ is linear and annihilates the affine part, so the $n-2$ projected hinges recover $Pu$. With every listed level present their coefficients are unique. If $Pu\ne0$, dividing by its weighted norm gives the locally optimal edit for the fixed row, by the [Fisher result](README.md). If $Pu=0$, choose zero. One common score and utility give zero. Two distinct scores with one utility per score are always an affine fit. Unequal utilities at tied scores rule out exact recovery by any such projected spline.

This construction uses the target utility to select the coefficients. Knots at every interior level can require as many as $n-2$ features per row. The theorem provides an upper benchmark for a learned selector with fewer features or shared weights.

## What a gap costs

For any three scores $a<b<c$, let $C(v)=(c-a)v_b-(c-b)v_a-(b-a)v_c$, indexed by the corresponding keys. If no knot lies strictly between $a$ and $c$, every available edit is affine there. Its contrast vanishes. Projection preserves the contrast, so any such edit $d$ obeys

$$
\|Pu-d\|_p^2\ \ge\frac{C(u)^2}{(c-b)^2/p_a+(c-a)^2/p_b+(b-a)^2/p_c}.
$$

To see sharpness, divide the three signed coefficients of $C$ by their respective probabilities and set every other coordinate to zero. This utility is orthogonal to the constant, scores, and every permissible edit. The zero edit then attains the lower bound. On a grid using score knots, omitting any one interior level leaves such a gap.

## Why a perfect representation can learn slowly

Take three scores $(0,\varepsilon,2\varepsilon)$ and a utility spike $(0,1,0)$. The unique midpoint coefficient is $-2/\varepsilon$. Lean proves a finite obstruction. If $\varepsilon|w|\le1$ and all three probabilities are at least $1/6$, the projected squared error is at least $1/36$. The mass condition holds for $0<2\varepsilon\le\log 2$.

For a separate synthetic optimization check let $g=P(z-\varepsilon)_+$ and $r=Pu$. Minimize $\tfrac12\|r-wg\|_p^2$ from $w=0$ with gradient descent and step size 1. Since $g=-\varepsilon r/2$, the curvature is $\lambda=\varepsilon^2\|r\|_p^2/4$. After $T$ updates the fraction of squared error left is $(1-\lambda)^{2T}$. At 1,024 updates this is **0.10%** for a gap of $1/4$ and **97.26%** for $1/64$. The neutral signal stays substantial in both cases. This is a one-parameter quadratic. Normalizing the nonzero direction would give unit curvature in that example. Downstream training need not follow that quadratic.

## Do real queries want the same curve?

We froze the six two-layer decoders with a learned projected hinge from the [earlier comparison](README.md). We used 64 previously seen Web windows with 4,096 predictions per start. At updates 1, 64 and 256 we removed each layer’s bend in turn and differentiated the total correct log probability with respect to its attention probabilities. We removed the constant and temperature components under each row’s attention weights. We measured the fraction of remaining squared length captured by a least-squares projection.

Hinges used offsets 0, −1, +1, −2, −0.5, +0.5 and +2 weighted score standard deviations around the weighted mean. One fit received a separate set of coefficients per query. A second fit shared them across all queries within each head. Both saw labels. At update 256 the results were as follows.

| Bends | Per query | Shared within head | Expected shared capture after independent random signs |
|---:|---:|---:|---:|
| 1 | 19.299% | 0.01276% | 0.00490% |
| 3 | 35.151% | 0.02613% | 0.01384% |
| 7 | 49.751% | 0.04878% | 0.03555% |

![Local and shared directions, layer by layer](knots.svg)

The first layer’s shared capture reached only 0.02885%, below the 0.1% threshold. It exceeded the sign reference on three of six starts. Layer two reached 0.14005% and exceeded it in six. The joint rule required both layers. Direct singular-value checks reproduced the conclusion at both numerical cutoffs. The [energy table](spline_energy.csv) uses fractions. Layer 0 combines both layers. The denominator changes with the checkpoint. A high percentage in this table does not imply an improvement of that size in next-token loss.

## Can the prefix help choose a single bend?

We formed eight disjoint groups of Web hosts, one window for each of 512 hosts. All hosts had been seen by the base decoder. A regularized linear predictor used 59 features from the prefix, including query, score and value summaries, to predict a local slope. Each head used 59 weights and an intercept. We estimated slopes on the other seven folds, bounded them with tanh, and actually applied the changes in both layers. Against the original learned bend, the predictor saved 0.01111 millinats per target [−0.00397, +0.02599]. Four of six starts favored it. The 95% interval uses 20,000 paired host draws and a Bonferroni adjustment over 15 contrasts, conditional on the fixed fits. The [scores](probe.csv) and [paired contrasts](probe_contrasts.csv) use block 3 for both layers.

## What transferred to new publishers?

We refit on all 512 windows and froze the controllers. The matched control changed attention temperature using the same inputs and number of fitted coefficients. Two new technical publishers supplied **58,624 targets**, shared across six starts. Godot Engine contributed 139 posts on 138 dates and OpenTelemetry 114 posts on 108 dates. Source and exact 32-token overlap screens passed on the available reference banks. Paraphrases remain possible. This tests new publishers within technical prose. Calendar dates overlap training.

![Paired loss contrasts for the adaptive bend](publisher.svg)

The adaptive bend beat the shuffled control in all six starts on both publishers. Temperature adjustment produced lower average loss on both, moving about twice as much probability mass. We required gains of at least five millinats against plain dot and one against each other primary comparator, positive adjusted lower bounds, at least five agreeing starts and positive savings with any publication date omitted. The harm rule reverses the signs. No comparison reached those effect thresholds. Intervals used 50,000 paired date resamples weighted by target count separately per publisher and adjusted for eight contrasts, conditional on the six fits.

[All nine scores](publisher_scores.csv) include mean log loss in nats, perplexity of that mean, and top-one accuracy as a fraction. First denotes Godot Engine and second denotes OpenTelemetry. A is the adaptive bend, B adaptive temperature, P the original trained bend, Z both bends reset, D plain dot, T separately learned static temperature, K an intercept, S score-only features and R a shuffled training signal. The [contrast table](publisher_contrasts.csv) gives positive savings to the bend. These are pilot results on a small model. The new publisher comparison evaluated a single bend per head.

## Reproduce the mathematical checks

Use Lean and Mathlib 4.23.0. From this directory run the supplied script inside that environment. It compiles the four modules with warnings treated as errors and compares every theorem name to the standard-axiom audit. The independent Python check uses only the standard library.

```sh
LEAN_BIN=lean lake env bash verify.sh
python3 -B spline_checks.py
```

[Spline.lean](Spline.lean) adds 47 statements to the earlier 119. The [numerical checks](spline_checks.json) include 1,092 exact rational rows and 3,834 interior triples. See the theorem names one_bend_limit, one_bend_sharp, two_bends and spike_floor. Only the mathematical fixtures can be rerun from this folder. The empirical tables are aggregate evidence and omit private inputs and checkpoints.
