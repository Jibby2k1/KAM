# Distant tokens compete with recent evidence

Giving the latest three positions priority reduced plain full-prefix perplexity from 145.36 to 136.32 for dot and 144.57 to 134.51 for radial on PNNL. Three-position attention still won at 125.98 and 125.67. Both scorers beat an equally sized spread control. The correction recovered part of the loss without establishing a shared signed-training gain.

At equal scores each additional token takes weight from every other token. We replaced the **sum** of distant exponentiated scores in the denominator with their **mean**. Subtracting log of the remote count from each distant score implements this exactly. Three recent keys now share three quarters of the weight when all logits agree and there is at least one older key. A single exceptional distant score can still win, although the required score rises with length. [Lean derivation and scope](proof/README.md)

## What changed during learning?

![Attention by layer and checkpoint](attention.png)

On the eight development windows, plain dot started at about 75% weight on the latest three tokens in each layer. By update 2,048 the first layer assigned 82.4% and the second 52.6%. The gap between the most and least local heads averaged 1.6 percentage points in layer one and 40.0 in layer two. Plain radial showed a similar split, with gaps of 2.0 and 33.1 points. We measured the gap within each fit before averaging so arbitrary head order cannot explain it. These averages do not show stable head identities, task specialization or causal use of distant evidence. [Both scorers and effective weights](attention.csv)

## What changed in predictions?

The 1,024 previously studied reports contribute 153,600 targets per model. With six starts crossed with four orders, plain dot saved 64.24 millinats over full attention and still cost 78.86 relative to local attention. The corresponding radial numbers were 72.15 and 67.97. The correction therefore recovered about 45% and 51% of the respective loss gaps. These are descriptive ratios of means. Giving equal priority to three spread positions performed worse than favoring recent tokens with both scoring rules.

Signed training under the recent prior saved 4.40 millinats over clamped training for dot [1.53, 7.39]. Radial saved 1.51 [−0.62, 4.54]. Neither interaction with the full-prefix training advantage qualified. The shared promotion rule failed. This test does not establish a general radial advantage.

[All scores and adjusted intervals](metrics.md) · [Protocol and contrast definitions](PLAN.md) · [Decisions](decision.log) · [Independent audit](audit.log) · 24 completed L4 jobs, 11,311 GPU seconds

The release includes aggregate scores, code and the formal proof. Run `python decision.py` on these tables to check the decision. Recomputing the plots and bootstrap requires the private per-fit arrays.
