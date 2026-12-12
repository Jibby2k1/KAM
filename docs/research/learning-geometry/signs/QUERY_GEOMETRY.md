# What changed when the query learned to bind two signs?

The answer was already expressible at initialization. Across 512 random starts, **every frozen feature map could represent the exact answer** with the right readout. Letting the hidden features move still reduced prediction error within 512 updates. That is evidence for useful feature learning in this small model. An ordinary neural network with the same parameter count did just as well within the precision of the comparison.

![A two-key query recovers the xy coefficient. A supplied product learns faster. The matched MLP closely tracks the query. Freezing the initial features slows learning.](emergence.png)

[Aggregate measurements](EMERGENCE.json) · [Plot script](plot.py) · [Initial geometry](GEOMETRY.json) · [Lean proof](CubeParity.lean) · [Axiom audit](CubeParity.audit)

## A task with a known answer

Draw three independent fair signs $x,y,h$. A binary outcome has probability $p=0.5+0.2xy+0.2h$ of being one. A positive record $h$ always helps. The effect of $x$ changes sign when $y$ changes sign. In the affine control, $x$ replaces $xy$.

The signals can add or cancel, so the binding probabilities are $0.1,0.5,0.9$. The correct log odds are $q_*=\log(3)(xy+h)$. Score two fixed keys $\pm 1/2$ by a scalar query and read their one-hot values. The probability of word one is $\sigma(q)$. Equal-norm radial scores have the same log odds here. The experimental mechanism is the query map.

For $r=(x,y,h)$ the KAM query uses the active output coordinate of an affine map plus a residual branch with eight bias-free SiLU units.

$$
q(r)=\beta^\top(1,r)+\sum_{j=1}^8 c_j\,\mathrm{SiLU}(u_j^\top r).
$$

This is also a residual multilayer perceptron. A conventional seven-unit SiLU network with hidden biases, output bias and no skip has the same 36 parameters. The matched affine branch replaces SiLU by the identity. A smaller four-parameter control receives $(1,x,xy,h)$ directly. All train on labels alone.

## Reading off the interaction

Average over all eight inputs. The coefficient $C=E[xy\,q]$ measures the change in how $x$ matters when $y$ flips, averaged over $h$. More precisely, at each $h$ take the sum of logits for equal signs minus the sum for unequal signs, divide by four, then average the two results. The target is $C=\log 3$. Affine logits give zero.

At update 512, **510 of 512** SGD streams and **503 of 512** Adam streams reached the specified range $0.75\le C/\log(3)\le1.25$. On the affine task the average normalized interaction stayed within 0.0004 of zero. Removing the fitted $Cxy$ term while holding every other coefficient fixed raised loss by 108.61 and 108.31 millinats per token. The figure subtracts the average cost of removing the fitted $xh$ or $yh$ component. These controls delete one dimension each. The removed energies can differ.

| Binding at update 512 | SGD | Adam |
|---|---:|---:|
| Matched affine branch | 105.976 | 105.837 |
| Four-parameter dot | 104.561 | 105.010 |
| Frozen random features with trained readout | 41.905 | 18.108 |
| KAM query | 6.321 | 9.122 |
| Conventional MLP | 6.083 | 9.175 |
| Four-parameter supplied product | 2.271 | 3.024 |

Values are millinats per token **above** the best possible loss of 0.509115 nats. Lower is better. The paired gain over the conventional MLP was −0.237 [−0.556, 0.102] for SGD and +0.053 [−0.580, 0.666] for Adam. Both intervals exclude the specified one-millinat advantage. Giving the model the exact product was better by 4.050 and 6.098 millinats. On the affine task the KAM query cost 0.574 and 0.985 millinats more than four-parameter dot.

## Was the answer missing from the initial map?

This additional check asks a different question from the training test. For each random initialization, form the three-by-eight matrix of hidden-unit coefficients along $xy,xh,yh$. The matrix had rank three in all 512 draws at singular-value tolerance $10^{-12}$. An analytic minimum-norm branch readout can therefore set the three coefficients to $(\log 3,0,0)$. The affine skip absorbs the constant and linear terms. The missing three-way term is exactly zero by the proof below.

The largest absolute logit error after this construction was $1.29\times10^{-14}$. The median required branch readout norm was 9.97. This calculation uses the known answer and serves as a representation check. It does not establish why the optimizer took a particular path.

The measured mean squared $xy$ coefficient per hidden unit grew from 0.00252 to 0.05877 under SGD and 0.11000 under Adam. This magnitude depends on scale. Two interventions help interpret it. Restoring the initial input matrix with the final readout left in place broke their alignment. Refitting the readout from scratch on frozen features also gave worse predictions at the same budget. Both support a finite-budget benefit from moving the inner weights. With both branch matrices initialized to zero, the branch had zero gradient and stayed identical to dot. With random inner weights and zero output weights, the inner weights can first move on update two.

## An exact limit, regardless of width

Can this query learn an arbitrary three-way interaction by adding units? The following identity settles the case of three signs and no hidden biases.

$$
\mathrm{SiLU}(t)-\mathrm{SiLU}(-t)=t.
$$

Subtract the logit at $-r$ from the logit at $r$. The difference is linear in $r$. Pairing each corner with its opposite therefore gives $E[xyh\,q]=0$ for any finite width and any weights. For a **different**, pure parity law $p=1/2+a\,xyh$, with $|a|\le1/2$, convexity of log loss at zero gives

$$
E[\log(1+e^q)-p q]\ge\log 2-a E[xyh\,q]=\log 2.
$$

The zero logit attains the bound. Lean 4.23.0 with Mathlib v4.23.0 checks eight statements including cancellation and this sharp risk bound. The theorem concerns logits of the specified single bias-free hidden layer. It leaves biased or deeper maps open. The proof establishes a structural limit separately from the measured two-sign learning curves.

## How the comparison was made

Each law used 512 streams. Models and optimizers shared the draws and initial inner weights. Minibatches had 32 samples. SGD used step size 0.4, Adam used 0.04 with standard moments, bias correction and no decay. All scores are exact averages over the known law at six checkpoints. We indexed training updates as equally spaced checkpoints in the plot. Inputs recur during training, so this study cannot measure generalization to unseen inputs or text.

The final paired percentile intervals target 95% joint coverage over 16 comparisons using 12,000 stream resamples and Bonferroni adjustment. The two optimizers had to agree. Recovery required the stated coefficient band in at least 80% of streams and gains of at least 50 millinats over the matched affine branch and in the adjusted deletion test. Inner-feature utility also required over one millinat in each restoration and frozen-refit test plus positive hidden coefficient growth. These tests required positive adjusted lower limits. Both rules passed. A separate one-millinat gain over the matched MLP failed. Earlier checkpoints and the rank reconstruction are descriptive.

Run `python plot.py` with NumPy and Matplotlib to regenerate the plot from the aggregate JSON. Run `python cube_geometry.py` to reconstruct the initial maps and verify their digest and geometry. The aggregate package does not contain individual training streams.
