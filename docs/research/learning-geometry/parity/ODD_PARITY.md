# What four hidden biases change

A single layer of SiLU units with no hidden biases has a surprising limit. It can learn to multiply two signs, yet on a pure three-sign interaction its best possible log loss is the same as a fair coin. Giving four hidden units a bias makes the exact three-sign answer representable. Whether ordinary training finds it is a separate question.

[Lean construction](BiasedParity.lean) · [Compiler and axiom audit](BiasedParity.audit) · [Measured trajectories](ODD.json) · [Figure source](plot_odd.py)

## The obstruction

Imagine eight corners of a cube, each equally likely. Each sign in $r=(x,y,h)$ is either $-1$ or $+1$. At a corner with $xyh=1$, word one has probability 90%. At the opposite corner it has probability 10%. The correct log odds are $(\log 9)xyh$.

Write $\phi(t)=t/(1+e^{-t})$ for SiLU. The identity $\phi(t)-\phi(-t)=t$ means that a bias-free sum of such features, even with an affine skip, gives a linear difference $q(r)-q(-r)$. Pairing opposite corners yields $E[xyh\,q(r)]=0$. The tangent to binary log loss at zero then gives

$$
E[\log(1+e^q)-p q]\ge\log 2 - 0.4E[xyh\,q]=\log 2.
$$

Adding width leaves this limit intact. An output intercept cancels from every opposite-corner difference.

## A constructive repair

Choose four input weight vectors, one for each corner $u$ with positive parity. Give every hidden unit bias one. Sum their activations into $S(r)=\sum_u \phi(1+u^\top r)$.

| Corner of the input | Four preactivations, in any order | Sum of activations |
|---|---|---|
| Positive parity | $4,0,0,0$ | $A=\phi(4)$ |
| Negative parity | $-2,2,2,2$ | $B=\phi(-2)+3\phi(2)$ |

A unit agrees with its own corner on all three signs. It differs from each of the other positive corners on exactly two signs. Negating the input gives the second row. The gap simplifies to

$$
B-A=\frac{2(e^2-1)^3}{(1+e^2)(1+e^4)}>0.
$$

A scalar readout plus an intercept now suffices.

$$
q(r)=\log(9)\frac{A+B-2S(r)}{B-A}.
$$

Lean 4.23.0 with Mathlib v4.23.0 verifies seven statements, including strict separation and the exact probability at every corner. The theorem concerns existence. The trained models start from random weights and receive sampled labels.

## What training reached

![Three-sign cube with the correct probabilities, normalized interaction trajectories and population log losses.](odd.png)

**The predeclared two-optimizer rule failed.** With Adam, 494 of 512 streams reached the target band. With SGD, 33 of 512 did. This is a difference under two fixed training recipes. It does not establish a general optimizer ranking.

The target band requires $E[xyh\,q]/\log 9$ between 0.75 and 1.25. The decision requires at least 80% of streams inside it and five gains of at least 50 millinats with positive adjusted lower limits under each optimizer. The mean gains all cleared that threshold. The SGD finding shows why tracking the fraction of runs matters.

| Effect at update 512, millinats per word | SGD | Adam |
|---|---:|---:|
| Gain over even odds | 91.85 [76.37, 107.57] | 345.29 [338.40, 350.64] |
| Gain over unbiased, same parameter count | 95.46 [79.94, 111.10] | 349.30 [342.37, 354.69] |
| Gain over unbiased, same width | 95.41 [79.89, 111.05] | 349.24 [342.32, 354.68] |
| Cost of setting hidden biases to zero after training | 414.01 [341.06, 487.95] | 2138.88 [2077.79, 2194.11] |
| Adjusted cost of removing the parity coefficient | 118.61 [101.02, 136.80] | 390.99 [383.01, 397.98] |
| Gain over a conventional MLP | −28.59 [−41.46, −16.40] | −7.41 [−14.66, −0.88] |

The first five rows are the specified gain checks. Setting hidden biases to zero changes many parts of an already trained function. That can create extremely confident wrong predictions. The large cost is a sensitivity result. A more selective test subtracts only the fitted $E[xyh\,q]xyh$ term from the logit. The adjusted cost subtracts the mean cost of separately removing the fitted $xy,xh,yh$ terms. These controls match one removed dimension each, with different energies.

**The conventional MLP won the matched comparison.** Enabling all seven biases in the residual query also improved mean gains to 143.81 and 354.09, respectively, at a cost of three additional parameters. Supplying the exact product directly gave 366.92 and 366.26. The simpler one-sign and two-sign laws had the same conditional entropy. The four-bias model came within 8.25 millinats of optimal loss on both laws with both optimizers.


## Why can a reachable solution be hard to find?

The sample gradient of an output weight at even odds is $(1/2-Y)\phi_j$. With $\Phi$ the vector of hidden activations and $p=1/2+0.4f$, its population mean vector and the noise energy of a batch of 32 are

$$
g=-0.4 E[f\Phi],\qquad
E\|\widehat g-g\|^2
=\frac{0.25 E\|\Phi\|^2-\|g\|^2}{32}.
$$

The first equation measures the feature projection aligned with the missing term. The second follows because $(1/2-Y)^2=1/4$ on every binary label and the draws are independent.

A supplementary [initialization check](initial_signal.py) reconstructs all 512 starts per task. The ratio of root-mean-square signal to root-mean-square batch noise for the four-bias model's hidden-to-output weights was **2.422** for one sign, **0.644** for two and **0.044** for three. At three signs the initial gradient noise was about 23 times the signal in this block. These [numbers](SIGNAL.json) describe initialization. They cannot establish why a particular optimizer succeeded or failed.

Zero *initial* biases and permanently absent biases are different interventions. With zero initial biases each hidden feature has zero three-way contrast. At a zero readout its population gradient therefore vanishes. The hidden weights and biases also have zero gradient because the readout is zero. The affine skip is orthogonal to parity too. The exact population gradient is stationary there. A finite random minibatch can move a trainable model away from that state. Permanent absence of hidden biases retains the obstruction for every parameter setting.

## Study design and limits

The residual query is $\beta^\top(1,r)+\sum_j c_j \phi(u_j^\top r+b_j)$. All models start at even odds. The candidate's seven units use four trainable hidden biases, three fixed zeros and an affine skip. The matched eight-unit residual has no hidden biases. The conventional seven-unit MLP has seven hidden biases, an output intercept and no skip. Each uses 36 trainable coefficients. A same-width unbiased residual, a fully biased residual, frozen random features, four-parameter dot and a supplied three-way product complete the controls. Two fixed keys at $\pm1/2$ give the same log odds for dot and equal-norm squared distance.

Each law uses 512 independent streams, paired across models and optimizers. Train on 512 minibatches of 32 sampled binary labels with SGD at 0.4 or Adam at 0.04. Each test loss integrates over all eight inputs and both possible labels. Inputs recur during training. The comparison says nothing directly about held text, new input magnitudes or larger models.

The fixed decision uses 12,000 paired stream resamples, with Bonferroni adjustment for 16 final contrasts and 95% target joint coverage. Earlier checkpoints and the initialization analysis are descriptive. Run `python plot_odd.py` with NumPy and Matplotlib to redraw the figure from aggregates. Run `python initial_signal.py` to reproduce the initialization check.
