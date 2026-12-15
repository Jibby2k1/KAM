# The influence of starting weights outlasts their original predictions

**Which run you start from matters even after its original preferences fade.** In a three-by-three experiment on a small dot-attention decoder, the initial weights accounted for 88.0% of the variation in final forecasts. Only 1.78% of that between-start variation lay in the plane spanned by the original differences. The two percentages answer different questions.

![Changes inside and outside the initial plane](fixed.png)

## How to read the picture

Imagine three people who disagree about which token comes next. After studying the same material they still disagree just as much. But the tokens they disagree about could be entirely different. To tell these possibilities apart, keep the axes fixed while the forecasts change.

Each point on the left represents an initialization averaged over three training orders. The axes cover all differences between starts at step zero. They capture only a small part of the final differences. A point near the center can be far from the others in directions hidden by this picture. The right panel measures that hidden variation as well. The fixed-plane analysis followed inspection of the alignment cosines.

## A controlled experiment

We crossed three starting weight sets with three example orders, training six missing combinations and reusing the three original [standard dot runs](../relative-step/). Each run saw the same 4,096 training windows over four passes and 512 AdamW updates. We scored the same 2,031 punctuation positions with 56 visible pieces in previously examined PNNL reports. The sample includes 728 title families. The earlier [forecast pooling study](../forecast-pooling/) describes eligibility and overlap controls. This is a conditional diagnostic on one subset. It does not measure overall pretraining quality.

| What changed between two runs | Pairs | Mean Jensen–Shannon divergence | Log loss saved by averaging over the better fixed member |
|---|---:|---:|---:|
| Only initial weights | 9 | 76.58 | 65.65 |
| Only example order | 9 | 10.36 | 2.14 |
| Both | 18 | 77.42 | 66.53 |

Both numerical columns use millinats per eligible event. The final column averages the probabilities of two models and compares against the member with lower mean loss on this panel, selected separately for each pair. It requires two trained models. High disagreement alone does not guarantee a useful ensemble.

The primary comparison is 76.58 − 10.36 = **66.22 millinats** [62.34, 70.59]. It stayed positive when we omitted any one initialization or any one order, ranging from 62.59 to 68.74. The 95% interval resamples title families 20,000 times, paired across runs and conditional on this grid. Three initializations and three orders cannot establish a population-wide ratio.

![Separate maps and two full-space checks](geometry.png)

The top maps are independently fitted at each checkpoint by classical multidimensional scaling of the square root of mean Jensen–Shannon divergence. We aligned their orientations to the initial labels. This view shows similarity within a checkpoint. Its orientation cannot establish persistence across checkpoints. Two dimensions retained 87.2% of final centered embedding energy, with relative distance error 0.203. Use the fixed axes in the first figure for persistence.

## Why 88% and 1.78% can both be true

For each run take the square root of each token probability and concatenate across the same prefixes. This puts squared differences on the Hellinger scale. Subtract the grand mean. The centered vector for initialization i and order j is

    difference(i,j) = start(i) + order(j) + interaction(i,j).

The first two effects are centered row and column means. The residual has zero mean in each row and column. All three components are orthogonal when summed over the balanced grid. Dividing their squared lengths by total centered squared length gives **88.00% start, 4.69% order and 7.31% interaction**. These are shares of variation across forecasts, never shares of accuracy, knowledge or loss.

Now keep only the three centered row means. They sum to zero, so their original span has at most two dimensions. It had rank two here. At the endpoint their combined squared length was 95.3% of its initial value. Project them onto that original plane. The projected squared length divided by the endpoint row-effect squared length is **1.78%**. This tests persistence in fixed coordinates, including any rotation within the original plane. The raw cosine between stacked initial and final effects was 0.133. The five other label assignments ranged from −0.073 to 0.005. Six assignments are too few for a strong significance claim. A small projection does not exclude nonlinear dependence on the initial weights.

## Which differences depend on the passage?

![Token information and initial alignment](preferences.png)

Choose an initialization A and an order B independently and uniformly. Choose a history X uniformly from this panel and draw Y from that model’s next-token distribution. With the history known, the token carries 112.84 millinats of information about the pair of labels. Of these, 98.98 concern initialization alone, 6.65 concern order alone and 7.21 are the remaining interaction. In standard notation,

    I(A,B ; Y | X) = I(A ; Y | X) + I(B ; Y | X) + I(A ; B | X,Y).

Before the draw, A and B are independent given X. After conditioning on a particular output, the likelihood of an order may depend on the initialization. The last term is nonnegative. The [Lean file](Factor.lean) proves the finite positive-mass inequality behind this statement by comparing a grid with the product of its margins. The [axiom audit](Factor.log) uses standard axioms. The empirical values and model behavior are separate numerical results.

If the history is hidden, initialization information drops to 26.50 millinats and order information to 2.04. Both retain less than half. A binary indicator of whether the hypothetical sample equals the observed next token carries only 1.83 millinats of the 112.84 about the joint labels. Neither calculation estimates the amount of true knowledge learned. They describe differences among model distributions.

## Checks and limits

The first 32 training losses replayed exactly in all three original configurations. Training order hashes matched, and the diagonal pairs reproduced earlier scores. We independently recomputed the contrast, bootstrap and omissions, compared selected forecast distances with SciPy, and recovered the variance components from pair distances. All 2,031 direct prefix calculations at each checkpoint reproduced the fixed-plane cross products. We verified the posterior and entropy versions of the information calculation. Position selection, small scale and repeated study of this panel limit external claims. This experiment does not establish an advantage for spline attention.

[Forecast contrasts](pairs.csv) · [Variance shares](variance.csv) · [Projection coordinates](geometry.csv) · [Fixed axes](anchors.csv) · [Information and alignment](summary.csv) · [Primary interval and deletions](findings.log) · [Arithmetic checks](check.py). All machine-readable loss and divergence fields use nats. Only aggregate data are included.
