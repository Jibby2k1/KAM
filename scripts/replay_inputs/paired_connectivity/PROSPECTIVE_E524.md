# E524 · Paired ranking with equal axis exposure and unequal connectivity

## Hypothesis

Exposure to every query and key feature axis need not identify their held pairings. In a sign-consistent rank-one model, connectivity of the observed query–key graph determines which unseen pair signs are identifiable. A frozen learned rank-one scorer may fail to realize this information if optimization stalls. Unstructured ridge has no parameter sharing across distinct axis pairs. This generated study tests a learning mechanism and no architecture or native-benchmark comparison.

## Source roles and matching

Use 16 pure query axes and 16 pure key axes, split into two fixed blocks of eight on each side. The observed edge label is \(y_{ij}=a_i b_j\), with independent uniform signs for the query and key factor coordinates before a gauge copy. A query is \(e_i\); its two opposed candidates are \(+e_j/2\) and \(-e_j/2\). Their unmirrored candidate difference is \(e_j\). Both candidate orientations accompany every training and evaluation edge, with signs reversed under a mirror. Each observed edge is an equally weighted case. The canonical sign score is one matrix entry. The strict readout takes the sign, with exact ties failing and abstaining scores recorded separately.

The disconnected graph observes all 16 identity edges and each query's within-block cyclic successor. Each of the two bipartite components is a degree-two cycle. Replace successor edges \((7,0),(15,8)\) by \((7,8),(15,0)\) for the connected graph. Both sides remain degree two, with exactly 32 raw edges and 64 mirrored presentations. Every per-axis sign and label-position marginal remains balanced by mirroring. Each graph has exactly 32 independent unrestricted matrix-coordinate observations and covers the same individual query and key spans. Edges and graph degree are fixture-verified before any fitting.

Both conditions evaluate identical features at every edge outside the union of the two observed edge sets. Separate the **96 within-block** and **126 cross-block** unobserved direction edges, always including both original block orientations. No observed edge from either condition enters the held measure. The two worlds per seed keep every feature and position unchanged. World 1 negates both query and key factor signs in block two. Both disconnected signed observations are identical, while exactly the two connected bridge signs flip. All held within-block signs agree and every held cross-block sign reverses. World pairs are a deterministic matched contrast, not 24 independent trials.

Source and fit seeds are 524013, 524031, 524043, 524057, 524069, 524083, 524097, 524107, 524119, 524133, 524149, and 524161. NumPy PCG64 uses separate SeedSequence domains for the teacher signs and learner initial coordinates. Random initialization is shared bitwise by both graphs and worlds within seed. All held truth arrays are constructed after the entire prescribed fit snapshots are materialized. No validation-based setting changes, early stop, hyperparameter rescue or model selection. The only boundary around the held targets is the frozen source/fit order on generated data. This suite uses noiseless labels; statistical conclusions are conditional on the two registered graph topologies.

## Exact oracle and learned controls

An independent signed-graph traversal starts each observed component at arbitrary sign +1, propagates products along its observed edges, and checks every revisit for consistency. This oracle returns the resulting query–key product whenever both nodes have the same observed component. It abstains for cross-component relative signs. If two factorizations give the same observed products, their coordinatewise ratios are constant on each bipartite component. Therefore a same-component product is fixed and any cross-component product can be reversed while holding all observed labels fixed. On the matched disconnected worlds, every deterministic single-edge cross score is identical between worlds. A nonzero predicted sign obtains exactly one of two credits; a tie obtains zero strict credit and one-half fair-tie credit. Randomized rules independent of the hidden world have expected fair credit one-half. This is an identification result under the fixed paired world law.

The convex unstructured ridge control minimizes one half the sum of squared observed entry residuals plus \(2^{-7}\|W\|_F^2/2\). Every observed value is \(y/(1+2^{-7})\) and every unobserved entry is zero. Mirrored observations are folded into their independent edge average for both losses. The learned rank-one scorer uses \(W=uv^\top\), full-batch Adam on
\[
L(u,v)=\frac{1}{2m}\sum_{(i,j)\in E}(u_i v_j-y_{ij})^2
+\frac{2^{-7}}{2n}(\|u\|_2^2+\|v\|_2^2),
\]
with \(n=16,m=32\). Initial coordinates are independent N(0, .2²), fixed learning rate .04, betas .9/.999, epsilon \(10^{-8}\), and exactly 2,000 updates. Record states at ages 0, 50, 200, 800 and 2,000. Zero initialization is only a generated algebra fixture to check that both factor gradients vanish. It is never used for primary fits. Numerical signed errors from valid random optimization remain outcomes.

## Metrics and decision

At each age report strict edge sign accuracy, fair-tie accuracy, nonzero coverage, and whole-query accuracy over all unobserved keys in each registered role. Report training sign accuracy, objective and gradient norm and the count of seeds with both connected-world fits perfectly fitting the observed signs. All model statistics pool the two worlds per seed, maintaining paired graph and seed comparisons. Report paired seed effects and paired 95% percentile interval using 8,192 PCG64 draws with seed 524091. Ties retain their own coverage count; mirror accuracy equals canonical strict accuracy by construction.

The primary numerical contrast is connected-minus-disconnected **cross held strict accuracy at update 2,000**, with practical gate at least +20 percentage points, paired lower endpoint above zero, and at least 9 of 12 favorable seeds. Within-block transfer, early learning, fair ties, train signs and high-loss/underfitting counts are secondary. The exact oracle/indistinguishability conclusions stand regardless of the finite numerical outcome. An optimizer miss supplies no negative representation claim.

Execute only generated source locally. Release source, fixture, aggregate seed statistics, source/fit commitments and interpretation. No native source, experiment jobs, network, Git edits, scores from previous studies, or parameter claims about KAM.
