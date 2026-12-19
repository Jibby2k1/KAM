# Where should attention bend?

[Interactive lesson](https://www.raulv.dev/KAM/levels.html) · [Scorecard](../../BENCHMARKS.md) · [The score proof](proof/) · [The reader proof](class/) · [Learning dynamics](dynamics/)

**A model can have all the information needed to answer a question and still fail to use it.** Here we can point to the operation that loses a clue. Moving a bend earlier lets a small reader learn the missing interaction. A second reader with the same expressive power learns it more slowly under the same optimizer. On ordinary text the difference in prediction quality is much smaller.

## What the model learned

Two requests arrive together. The correct address is positive if two signs agree and negative otherwise. A distracting third sign usually gives away the answer in training. On the challenge test it usually points to the wrong address. A reliable reader needs to learn how the first two signs interact.

![Learned probability surfaces at four stages. One color initially dominates, then opposite corners become the same color.](pair/surface.svg)

Read the four corners. At update 16 the shortcut still leads the reader to choose the positive address at all four. By update 32 the sign of one clue changes the meaning of the other. The colored interior shows the fitted function on inputs outside the data. The four corners come from actual model evaluations with the shortcut held positive, averaged over all 32 noise patterns and six starts. The horizontal axis below uses saved updates, spaced equally.

To check the picture we evaluated the assignment margin $d$ on the 256 equally weighted binary inputs. For the true rule $U=AB$, the squared fraction along that direction is $E[dU]^2/E[d^2]$. This follows by minimizing $E[(d-cU)^2]$ over $c$ using $E[U^2]=1$. The fraction averaged about 20% at step 16 and 87% at step 32. It ignores sign, so we checked actual key choices separately. [Geometry](pair/geometry.csv) · [Trajectory](pair/paths.csv) · [Surface samples](pair/surface.csv)

## Which operation loses the clue?

Give the first reader $(A,B,C,N,1)$ and the second $(A,-B,-C,-N,1)$. Here $C$ is the shortcut and $N$ holds five nuisance signs. They must select opposite keys. Subtracting two affine scores cancels the common $A$. If the shortcut is a fair coin, a fixed-key affine reader gets exactly half the addresses right in expectation, with half credit for ties. Even direct supervision of the correct key cannot restore a missing input to that difference.

The projected hinge in our [score experiment](proof/) also has a precise limitation. At fixed inputs with variance above the numerical cutoff, two distinct score levels permit only a common offset. It disappears under softmax. Three or more distinct levels permit changes beyond temperature scaling. The ranking still stays fixed for finite tanh parameters and the initial Shannon entropy derivative vanishes. The proof includes the exception at tiny variance. In the two-key training run the cutoff never activated.

Bend the inputs first. Two absolute-value terms suffice because

$$AB=\frac{|A+B|-|A-B|}{2},\qquad A,B\in\{-1,1\}.$$

This is an existence proof. Training starts without these directions. The [second proof](class/) also shows that a ReLU with a free linear path and rescalable projection can express the same functions. For a coefficient $c$, write $az+c|z|=(a-c)z+c\,\mathrm{ReLU}(2z)$. The transformation preserves the bound on $c$. Only one paired assignment layer is restricted here. A dot product with **both factors learned from the input** can already express the interaction.

## What survived the controls?

The first study trained 240 readers. Each had 88 parameter slots. All used the same examples and 128 Adam updates, with unequal function dimensions and arithmetic. Each source randomly maps the two addresses to opposite signs. We independently flip 20% of labels in expectation. Perfect key retrieval therefore gives 80% expected answer accuracy.

| Shortcut in training | Shortcut at test | Fixed-key linear | Spline | Expected nats saved per output [adjusted interval] |
|---|---|---:|---:|---:|
| 87.5% | 50% | 50.2% | 100% | .3069 [.2871, .3273] |
| 87.5% | 12.5% | 13.4% | 100% | .5221 [.5087, .5349] |
| 50% | 50% | 50.1% | 100% | .1929 [.1923, .1934] |
| 50% | 12.5% | 38.7% | 100% | .1962 [.1957, .1968] |

We used 96 training, 48 calibration and 192 separate evaluation sources of 16 pairs each. The four conditions reuse the evaluation sources. At 87.5% training and 12.5% testing, swapping stored values under unchanged truth raised expected loss from .501 to 1.329 nats. Erasing A reduced key recovery to 40.5%. Ordinary spline passed all 36 checks against fixed-key linear controls, a single bit and interventions. Adding a Gaussian similarity term to ordinary loss passed 12 intervention checks and **zero of 24 extra-benefit checks**. This term measures agreement with a target change in log score. It does not estimate population entropy.

[Scoring functions](pair/core.py) · [Means](pair/summary.csv) · [Paired differences](pair/contrast.csv) · [Decisions](pair/decisions.csv) · [All-corner audit](pair/support.csv)

The [stronger comparison](controls/) used 384 new fits with previously unseen noise patterns, with and without a common rotation. The spline and ReLU each found every key in all eight challenge settings. The bilinear reader reached perfect key accuracy earlier in the skewed, reversed condition, then slipped to 95.82% on visible axes and 98.26% after rotation. We kept the final checkpoints. The spline passed none of the eight tests for a unique advantage.

Both studies averaged paired starts first and resampled 192 whole sources together 60,000 times. Bonferroni-adjusted 95% percentile intervals cover 72 and 120 comparisons respectively, conditional on fitted models and design. Improvements needed a mean of at least .01 nats or five points on the corresponding metric, a positive lower limit and at least five positive starts out of six.

## Why the speed of learning changed

![A controlled four-way experiment separates the strength of the nonlinear term from the extra slope.](dynamics/dynamics.svg)

We repeated the experiment on 24 independent simulated training panels with new rotations and starts. These are exact expectations on the reversed input law, including seen and unseen patterns. At step 32 the gap was **68.30 percentage points**. Doubling the absolute-value branch accounted for 54.79 points on average. Removing the coupled linear term accounted for 13.50. Both effects were positive on every panel. By step 128 ReLU led by only 0.29 points. The [factorial study](dynamics/) explains why the initial Adam update can move a parameter by the same amount while moving its contribution to the function by twice as much. This result is specific to the chosen optimizer, scale and data.

## Does the bend help next-token prediction?

![The top attention position changes by about five to seven percent, while gains stay far below one bit per thousand bytes.](text/query-effects.svg)

We trained 18 two-layer readers on an Apple GPU. Six paired starts used the same token order, training-frequency prior, tokenizer with 2,046 entries, 1,161,289 targets and 216 AdamW updates. For each query coordinate the [new code](text/query.py) adds $\tanh(b)f(q)$ with $b$ initially zero. We compared a linear gain $f(q)=q$, a spline $|q|$ and a smooth bend $q\tanh(q)$. Each had 261,342 parameters. The original dot reader has 96 fewer. We replayed that reference and independently rescored every endpoint on CPU.

The 67,927 targets span Web, Godot, OpenTelemetry, Electron and CCOS. Technical averages the latter four site losses equally. Web perplexity went from 228.54 to 228.47. Nine of ten adjusted intervals favor the spline, conditional on these fits. **All ten effects fell below the prespecified .001 bits per byte.** Each comparison used 30,000 paired draws by host or publication day within site. A win also required a positive lower limit, five positive starts and a positive effect under every single-source omission. All panels had been examined previously. These data cannot establish transfer to new publishers.

In a frozen layer, let $p$ be attention with the bend, $q$ attention without it, and $z$ the unbent logits. On the same causal support, substituting $\log q=z-\log Z$ gives

$$H(q)-H(p)=D_{KL}(p\Vert q)+(p-q)^\top z.$$

The final term was positive in 178 of 180 averages by head, layer, site and start. Much of the change concentrates attention on positions with already high scores. This is a descriptive local intervention. A separate end-to-end check retained one layer at a time. Keeping the second layer alone captured nearly all the small gain. Keeping the first alone slightly worsened both family means.

[Loss and accuracy](text/scores.csv) · [Six starts](text/seeds.csv) · [Paired estimates](text/contrast.csv) · [Attention](text/attention.csv) · [Entropy accounting](text/entropy.csv)

## When is better prediction evidence of new information?

![An invariant forecast gain can arise entirely from new information or from making existing information easier to read.](state/state.svg)

An old cue predicts a binary outcome 80% of the time. The state holds two signs. Their product recovers that cue with probability $(1+\rho)/2$. A linear reader of the signs predicts a fair coin. Giving it the cue saves **0.192745 nats** whether the product is useless or perfectly reveals the cue. In the latter case a small nonlinear reader can already get the same gain from the state. Masking the cue in a frozen nonlinear reader still costs .155 nats on average. The mask is outside the training distribution.

The [finite log-loss identity](../training/information/) separates conditional mutual information from the change in how well each model approximates its own best forecast. In this construction the true conditional information falls from .192745 nats to zero as the product becomes reliable. The paired forecasts and outcomes never reveal this difference on their own. We enumerated the ten laws and checked 7,920 checkpoint records. Repeating optimization changed seven of 240 nonlinear fits at a strict one-millionth-of-a-nat threshold. The largest difference in final risk was .0000161 nats. [Exact laws](state/oracle.csv) · [Reader comparisons](state/evidence.csv) · [Trajectories](state/trajectories.csv)

This distinction matters for [Príncipe’s information-theoretic learning](https://link.springer.com/book/10.1007/978-1-4419-1570-2). Quadratic information potential measures concentration through pairwise similarities. A distribution of errors may concentrate around a shared bias. Gaussian correntropy against zero measures closeness to zero at a specified scale. In our [three-vote study](../training/), a narrow pair score and two anchored scores disagreed with every one of 16 beneficial readout changes. They measured one directional residual. The score of a correct answer depends on the whole probability distribution.

Run `python3 verify.py` for aggregate checks and `node test.cjs` for the interactive examples. The two proof directories contain 95 checked Lean statements and axiom audits. The [controls](controls/) and [learning experiment](dynamics/) include standalone synthetic reruns. The text tables support aggregate checks without redistributing training text or model weights.
