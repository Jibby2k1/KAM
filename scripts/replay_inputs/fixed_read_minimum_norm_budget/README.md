# Optimize the update direction under an all-read retention cap

The generated fixture holds 32 old addresses, a new uniform top-eight read with seven old and one novel row, and a unit new output target shift. Choose a limiting parameter displacement $u$ satisfying $b^T u=1$, the observed old-read constraints, and an absolute change cap $d$ for every uniform top-eight old read. Each candidate uses the update direction $u/\lVert u\rVert^2$ and the same scalar step. Under this normalization, smaller endpoint norm means faster geometric progress. [Locked 12-seed comparison](protocol.json)

Eliminate the one novel coordinate and express the old coordinates in the null space of the observed old-read matrix. Minimize the squared Euclidean norm by adding the most violated signed top-eight subset constraints. The strongest negative and positive old means are attained by the lowest and highest eight coefficients. After certification of every old read, compare the feasible value against a dual bound for the subset of constraints that entered the solve. The archived solve matched explicit enumeration on **12** smaller control cells, each with **3,640** signed inequalities. Across **288** generated study cells the largest relative primal–dual gap was **2.24 × 10⁻¹²**. [Full generated panel](../../../results/general_benchmarks_evidence_loss/ld-generated-fixed-read-minimum-norm-budget.json.gz)

At the registered **0.05** cap, the blend and optimum both take a median **40** steps at rank four and rank sixteen. Zero of 12 rank-four seeds and one of 12 rank-sixteen seeds improve. The locked adoption threshold required five median steps and nine favorable seeds in each rank, and missed. At cap **0.25**, rank sixteen saves a median **one** step against the blend. The solver alone takes median **11.9 ms** and up to **2.91 s** across the nontrivial local solves. This timing excludes the shared construction of the old null space, iteration, and deployment.

## An exact limit on how many steps can be saved

The old read family includes a partition, so the old displacement sums to zero. If $s$ of the $k$ new addresses are shared with the $n$ old addresses, denote their contribution by $y$, the shared displacement sum divided by $k$. Average the constraints for old reads that include the shared addresses and fill their remaining slots from the complement. The average is $y(n-k)/(n-s)$, so $\lvert y\rvert\le d(n-s)/(n-k)$. Cauchy–Schwarz on the shared, old-complement, and novel groups gives

$$
\lVert u\rVert^2 \ge k^2\left[\left(\frac{1}{s}+\frac{1}{n-s}\right)y^2
                        +\frac{(1-y)^2}{k-s}\right].
$$

For $1\le s<k\le n/2$, a displacement constant within each of the three groups realizes the minimum quadratic under the cap in the relaxation with only old sum zero. This makes the lower bound sharp for that relaxation. Adding the remaining measured old-read constraints can only increase the norm. On $n=32,k=8,s=7$, a **0.01** cap permits at best **43** updates to the 1% residual, and **0.05** permits at best **40**, versus **44** for freezing. These are limits for the stated fixed-direction normalization and plain gradient step. The algebra was derived after the preregistered comparison. An exact rational replay checks **65,418** old subsets in **108** controls and the analytic limit against all 288 measured cells. [Rational verification](lower-bound-audit.json)

## Replay

Use NumPy 2.4.6 with SciPy 1.17.1. Independent runs matched all decisions, residuals, and optimizer results with separate Python hash seeds. Solver timings are separate fields and vary across runs. The archived prefit receipt records a solver recovery before any study aggregate could be written. The protocol and final feasibility thresholds stayed fixed. [Runner](run.py) · [Manifest](manifest.json)

~~~sh
OPENBLAS_NUM_THREADS=1 python3.11 -B scripts/replay_inputs/fixed_read_minimum_norm_budget/run.py "$OUTPUT"
python3.11 -B scripts/replay_inputs/fixed_read_minimum_norm_budget/check_lower_bound.py "$OUTPUT"
~~~
