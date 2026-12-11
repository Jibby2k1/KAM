# Does an information-aware update teach memory to predict better?

The useful distinction in this experiment is **what we change** versus **how we learn the change**. On 64 web hosts, a six-weight correction trained inside the set of past tokens lowered perplexity from 27.649 to 26.966. A previously fitted static correction reached 26.962. The online optimizer explains little of the final score relative to that reference.

[Rotate the coordinates](https://www.raulv.dev/KAM/fisher-coordinates.html) · [Research tree](RESEARCH_TREE.md) · [Numerical checks](receiver_checks/README.md)

![Learning at four checkpoints plus paired losses against the five strongest controls](../demo/online-fisher.png)

## What was held fixed?

The small decoder resumes at step 8,704 with its AdamW state. For each of three seeds (1101–1103), all receivers see the same 128 ordinary next-token updates and 124,154 training targets. Only the native loss trains the decoder. A separate six-weight reader adjusts the conditional probabilities inside the set of tokens available from earlier context. This setup isolates the reader update. The [earlier gate study](RECEIVER_FISHER_OPTIMIZER.md) instead learned how much probability to give a copy mixture with the decoder frozen.

All live readers start from the [same mass-preserving scalar mixture](MASS_CONSERVING_READER.md). The six features are the conditional log probabilities of a candidate under the native, stock and scalar predictions, plus its frequency, nearest distance and best suffix depth. The three log probabilities are divided by five. The other inputs use log-one-plus divided by three, eight and three respectively. No hidden-state cosine enters the head. Substituting other target labels on the initial diagnostic batch left the features unchanged.

The 53,999 FineWeb-Edu evaluation targets come from 64 distinct hosts disjoint from the update data. These hosts have appeared in previous development experiments. Of the targets, 38,205 belong to the visible support and 15,794 fall outside. Every constrained arm leaves each miss probability exactly equal to the current native prediction. The decoder can change that native prediction during training. The stock mixture can freely move probability across the boundary. The static affine reference used earlier fitting and selection data and clips its output at ±8.

## Derive the update from a prediction

At a fixed prefix let $m$ be the model's probability that the next token belongs to support $S$. Inside $S$ let $q$ be a normalized base distribution. A score change $s_i$ gives the new conditional distribution

$$
q'_i=q_i e^{s_i}/Z,\qquad Z=\sum_{j\in S} q_j e^{s_j}.
$$

Total support mass remains $m$. The forward KL of the entire prediction is exactly $mK$, where $K=\log Z-\mathbb E_q s$. Indeed, outside $S$ the probability ratio is one, and inside $S$ the log ratio is $\log Z-s_i$. Empty support makes no contribution.

For an affine change $s_i=x_i^\top d$, the first derivative of $\log Z$ is the feature mean and the second derivative at zero is the feature covariance. This yields the predictive Fisher $F=\mathbb E_{\text{batch}}[m\,\mathrm{Cov}_q(x)]$. Its eigenvectors tell us which directions change the model's probabilities fastest locally. The observed gradient is different. Only a hit contributes the vector $\mathbb E_q x-x_y$.

Use the bias-corrected first moment of the loss gradient with decay 0.9. Solve against $F+\lambda I$ with $\lambda=0.01\,\mathrm{tr}(F)/6+10^{-8}$. The diagonal version keeps only the diagonal of $F$. The permutation control cyclically shifts the rows and columns of $F$ without rotating the gradient. Scale each direction by bisection to match the **exact** average forward KL of the simultaneous Adam 0.03 update on that fitting batch. This replaces the second-moment scaling of Adam. It uses the established [natural gradient framework](https://arxiv.org/abs/1412.1193) in a small receiver where movement in prediction space can be computed directly.

At every step each arm starts from its own prediction with the same decoder. The constraint excludes the movement of the shared decoder. Across 1,152 step comparisons the largest relative KL error was $1.20\times 10^{-7}$ or less. The other Adam rates are independent controls with different movement budgets. Computational work differs between optimizers. Bootstrap intervals resample whole hosts 4,000 times, keeping all paired seeds together and weighting by target count. Perplexity is the exponential of the mean log loss.

| Prediction at step 128 | Perplexity | Full Fisher gain over this row, millinats per target |
| --- | ---: | ---: |
| Native decoder | 35.576 | +277.093 [239.629, 314.505] |
| Stock copy mixture | 27.329 | +13.361 [8.108, 18.432] |
| Frozen scalar | 27.649 | +25.011 [18.944, 31.310] |
| Static affine | 26.962 | −0.143 [−0.859, 0.590] |
| Adam 0.01 | 27.149 | +6.773 [4.712, 8.983] |
| Adam 0.03 | 27.007 | +1.505 [0.635, 2.462] |
| Adam 0.10 | 26.980 | +0.516 [−0.089, 1.160] |
| Permuted Fisher | 27.018 | +1.935 [1.098, 2.792] |
| Diagonal Fisher | 26.968 | +0.065 [−0.110, 0.256] |
| Full Fisher | 26.966 | Reference |

The registered optimizer test **failed**. Full Fisher had to beat Adam 0.03 and diagonal Fisher by at least 0.5 millinats per seed and beat the other two Adam rates and permuted Fisher in all seeds, with positive lower bounds throughout. The diagonal contrast fails and Adam 0.10 remains unresolved. The separate requirement to beat the static affine model also fails. The supported result is narrower. Full Fisher improves over Adam 0.03 at this matched movement budget, and all of that gain is on hits. [Four ages, paired estimates, KL checks and hashes](ONLINE_FISHER_RESULTS.json)

## Why did the early lead shrink?

Write $H=1$ on a support hit and zero otherwise. The exact log gain at the observed token relative to the scalar base is

$$
G=\underbrace{H(s_y-\mathbb E_qs)}_{L}
-\underbrace{mK}_{P}
-\underbrace{(H-m)K}_{C}.
$$

For a hit, subtracting both costs just subtracts $K$ from the centered score. For a miss the two costs cancel exactly. $L$ measures movement toward the observed token relative to the old conditional mean. $P$ prices how far the forecast moved. $C$ corrects for how often support was actually hit in the rows where that movement was expensive. It can be nonzero even if $H-m$ averages to zero. This identity uses finite changes and also applies to the clipped static score.

![Eight changes of basis, the original basis, and a step-by-step breakdown of the full Fisher gain over Adam](../demo/fisher-basis.png)

| Training step | Extra alignment $\Delta L$ | Extra prediction cost $\Delta P$ | Extra correction $\Delta C$ | Net gain over Adam 0.03 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 8 | 4.729 | 0.466 | 0.258 | 4.006 |
| 32 | 19.131 | 7.553 | 3.598 | 7.980 |
| 128 | 13.473 | 8.223 | 3.746 | 1.505 |

Values are millinats per target. Each head is compared with the same scalar prediction at that age, then the two comparisons are differenced. Matching training steps does not fix the distance to that common reference on evaluation hosts. From step 32 to 128, the extra alignment shrank by 5.66 millinats and the two extra costs together rose by 0.82. Relative to diagonal Fisher at step 128, 2.504 of extra alignment paid 1.586 in prediction cost and 0.853 in correction, leaving 0.065. Differences use unrounded terms.

In an independent replay of the same decoder trajectory, the parameters and Adam fingerprints agreed at the four checkpoints. Across all seven constrained corrections, the largest pointwise identity error was below $3.3\times10^{-15}$ nats. Direct categorical KL agreed within $2.6\times10^{-15}$. The first replay entry point conflicted with an existing module and stopped at import. The corrected entry used the same calculations and fixed weights. [Replay and term intervals](ONLINE_ACCOUNTING_RESULTS.json) · [Lean proof](MemoryTilt.lean) · [Axiom audit](MemoryTilt.audit)

For any two changes A and B from a common base on the same finite panel with **equal summed predictive cost**, the $P$ terms cancel. Their remaining discrepancy from the alignment difference equals $-\sum_i(H_i-m_i)(K_{A,i}-K_{B,i})$. Its magnitude is at most $\lVert H-m\rVert_2\lVert K_A-K_B\rVert_2$. A common scalar budget leaves the distribution of cost across contexts free. The measured final endpoints above have different costs, so the table retains all terms.

## Does the choice of coordinates matter?

Under an orthogonal change of features $U$, the full system transforms as $F'=U^\top F U$ and $g'=U^\top g$. The trace and isotropic damping are unchanged. If $(F+\lambda I)d=g$, then $(F'+\lambda I)U^\top d=U^\top g$. Thus solving in the new coordinates and mapping back gives the original direction. Positive damping ensures uniqueness for a positive semidefinite Fisher. This statement uses exact orthogonal reparameterization.

Taking the diagonal destroys this guarantee. Put probability $1/4,1/4,1/2$ on centered score vectors $(1,2),(1,-2),(-1,0)$. Their covariance is $\mathrm{diag}(1,2)$. With right-hand side $(1,0)$ the solve points horizontally. Rotate the coordinates by the matrix with columns $(3/5,4/5)$ and $(-4/5,3/5)$. The rotated matrix has diagonal entries $41/25$ and $34/25$ and off-diagonal entry $12/25$. Delete the off-diagonal and solve. After mapping back, the second coordinate becomes

$$
\frac{-84}{(25\lambda+41)(25\lambda+34)}.
$$

For every finite $\lambda\geq0$ this is nonzero. No positive rescaling can put the result back on the original ray. [Worked interactive example](https://www.raulv.dev/KAM/fisher-coordinates.html) · [Full proof and witness](FisherCoordinates.lean) · [Axiom audit](FisherCoordinates.audit)

### Test with the same six inputs

Freeze eight random rotations before measuring their losses. Each rotation defines one entire diagonal training trajectory. Match all steps to the archived Adam 0.03 prediction budget. Preserve the decoder replay and average the eight **losses** within each host before resampling. The rotation comparison passes its own 0.5-millinat-per-seed and positive lower-bound rule. It leaves the original optimizer decision unchanged.

| Full Fisher gain, millinats per target | Step 8 | Step 32 | Step 128 |
| --- | ---: | ---: | ---: |
| Over diagonal in original coordinates | 1.713 | 1.667 | 0.065 [−0.110, 0.256] |
| Over the average of eight rotated diagonals | 3.765 | 6.115 | 1.013 [0.332, 1.734] |
| Original diagonal over average rotated diagonal | 2.052 | 4.449 | 0.948 [0.416, 1.509] |

The full solve in the first rotated frame agrees with its original-frame direction to within $1.5\times10^{-14}$ relative error. A diagonal solve with a signed permutation also reproduces the original. The eight final full-versus-rotated gaps range from −0.381 to +1.991 millinats. One rotation favors the diagonal. The coordinate choice matters even though the available features and model class stay fixed. These eight fixed rotations supply a stress test. They do not identify an optimal basis or establish a generally superior optimizer. [All eight fits and numerical checks](FISHER_ROTATION_RESULTS.json)
