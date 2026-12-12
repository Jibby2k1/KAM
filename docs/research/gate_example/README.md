# What can the next word teach a memory gate?

The model has two decisions to make. How much probability should go to words in memory? Which of those words should get it? This CPU example separates the two decisions and checks what the gradient can learn from a single word.

## Run the example

From the repository root, in a Python 3.12 environment with pip, run

```sh
cd docs/research/gate_example
python3 -m pip install "numpy>=1.26" "scipy>=1.12" "torch>=2.2"
export PYTHONPATH=../odds_example
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B run_checks.py
```

The final line should read `All seven generated CPU checks passed.` Leave assertions enabled. Each `test_*.py` also runs on its own with the same environment. The only project dependencies are in the sibling [odds example](../odds_example/). No checkpoint, corpus, network connection or GPU is needed after installation.

## Four gates on the same features

Write $p$ for the decoder distribution, $S$ for the memory set and $b=p(S)$. Let $h$ be a learned distribution on $S$, $c$ the normalized copy votes there, and $k$ the decoder conditional outside $S$. For each eligible prefix, a gate $g$ mixes two distributions as $q=(1-g)L+gU$.

| Gate | $L$ | $U$ | Resulting mass on $S$ |
| --- | --- | --- | --- |
| `free` | $k$ | $h$ | $g$ |
| `lower` | $b h+(1-b)k$ | $h$ | $b+(1-b)g$ |
| `convex` | $p$ | $h$ | $b+(1-b)g$ |
| `raw` | $p$ | $c$ | $b+(1-b)g$ |

The free gate starts at the stock probability of the event. The others start at the stock copy share. Each fits 14 coefficients using the same design, five starts and a ridge penalty. Statistics come from the fit sample. A separate calibration sample selects the strength of the clipped logit correction. Empty and universal memory sets retain their deterministic event and fallback word laws.

If the two components agree on a word, seeing that word tells us nothing about which component supplied it. In general the posterior probability of the upper component is $r_y=g U_y/q_y$. The derivative of the word's negative log probability with respect to the gate logit is $g-r_y$. Its squared value averaged under $q$ gives the model's Fisher information. This quantity measures local sensitivity under the forecast. A higher value alone says nothing about accuracy on new text.

## What the checks establish

1. [Fit and calibration](test_fit.py) check gradients and Hessians by finite differences, reject overlapping fit and calibration groups, verify that recalibration leaves coefficients fixed, and independently recover grouped losses and calibration counts. [Paired scoring](paired_scores.py) splits token loss into the binary event loss and the word loss conditional on that event.
2. [Crossed interventions](test_cross.py) switch the fitted copy share and memory distribution in both orders. The two order-averaged contributions sum to the total log-score gain. With $A,B$ the two copy shares and $Q(a,d)=(1-a)p_y+a d_y$, the interaction is $\log[Q(B,c)Q(A,h)/(Q(B,h)Q(A,c))]$. Its sign follows from $(B-A)(c_y-h_y)p_y$. A word outside memory has zero interaction. Either sign is possible inside memory.
3. [Information](test_fisher.py) compares every fitted law with direct vocabulary sums for Fisher information, component mutual information and negative curvature. It checks the projection of the free law, then differentiates the log normalizer of an exponential tilt. The gradient must equal the tilted feature mean and the Hessian its covariance on each nonempty row. An empty row uses a constant zero placeholder.
4. [Optimizer](test_optim.py) checks sparse probability sums against dense laws, the derivative of forward KL along a step, and ordinary Adam against PyTorch. The optimizer study uses the convex gate without the fit procedure's ridge, clipping or shrinkage. Each of five directions takes 128 steps targeting a mean $D_{\mathrm{KL}}(q_{\mathrm{old}}\Vert q_{\mathrm{new}})$ of $2\times10^{-6}$ nats on the current batch. The directions differ in the denominator's second moment. They use the squared batch gradient, average individual squared gradient, event Fisher, latent-component Fisher or full-token Fisher. Four ordinary Adam rates run separately.
5. [Schedule replay](test_schedule.py) selects an ordinary Adam rate on calibration loss and matches its measured sequence of KL steps across all five directions. The original Adam path must replay. The solver also rejects flat directions and unreachable targets. Matching stepwise KL leaves the directions, parameter paths and compute costs free to differ.

## Scope

The suite checks the arithmetic of [fitting](matched_gate.py), [information](gate_information.py), [swaps](cross.py), [updates](optim.py) and [schedule replay](schedule.py) on generated examples. Some fixtures use synthetic feature columns to stress the algebra. The vocabulary test also builds the six actual prefix descriptors with `token_law.prepare`. Scores are in nats. Aggregate losses as sums divided by the corresponding target counts. Restrict gate-information averages to eligible prefixes. Numerical residuals can vary slightly across libraries.

The fixtures cannot reproduce corpus-level effect sizes, uncertainty intervals or a ranking of trained models. The five starts check local stationarity and curvature. They provide no global optimality guarantee. A swap attributes differences between these two fitted forecasts on fixed inputs. It cannot establish that training discovered a distinct internal circuit.

## Extending the scalar calculation to the fitted gate

With the same environment, run `python3 -B test_spectrum.py` for an additional [directional EM check](../MIXTURE_SPECTRUM.md). This standalone example computes the generalized eigenvalues and tests centered perturbations using new logistic solves. It also checks a reduced representation on generated rows with a repeated column.

## Replace two cues and retrain

With the same working directory and environment, run `python3 -B test_descriptor.py` for the nine feature choices, five starts and four gate families. Run `python3 -B test_standalone.py` for predictions computed without the learned conditional distribution. Both run in the suite above. The second test compares a full vocabulary calculation against scalar target probabilities on 1,686 generated prefixes with two different sets of labels. Neither test uses article text.

[Study](../GATE_CUES.md) · [Interventions and controls](../GATE_CUE_PROTOCOL.md) · [Why the starting slope is an upper bound](../CUE_ALIGNMENT.md)
