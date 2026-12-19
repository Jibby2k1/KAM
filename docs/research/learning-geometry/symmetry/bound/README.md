# How much could perfect routing improve a prediction?

Suppose the reader and its available memories are fixed. We let a hypothetical router see the correct answer and choose each match independently. **An upper bound on this router also limits every learned rule using the same centered updates.** A small bound would give a reason to investigate the available memories or the form of the update before fitting another router.

[Lean proof](Bound.lean) · [Axiom audit](audit.log) · [Verification script](proof.sh)

## From matching to a box of possible changes

Let $P$ be a strictly positive probability distribution on a finite vocabulary and $y$ the correct token. There are $m\ge 3$ donors. Each donor residual $R_a$ is its observed one-hot label minus its original forecast. For an unordered candidate pair $e=(a,b)$ and a third donor $j$ serving as reference, let $p_{ej}$ be the probability of choosing $a$. The centered logit update for this arrangement is $(p_{ej}-1/2)(R_a-R_b)$.

Average over the $m-2$ references for a pair and then over the $m(m-1)/2$ pairs. Write

$$
A_e=\frac{R_a-R_b}{m(m-1)},\qquad
g_e=\sum_j w_{ej}(2p_{ej}-1),\qquad
d=\sum_e g_e A_e.
$$

The weights are uniform in this example. The proof accepts any nonnegative reference weights summing to one within each pair. The pair normalization is part of the supplied directions $A_e$. The theorem `assignment_edit` proves the reduction to $d$. The theorem `effective_allowed` gives $|g_e|\le1$. Conversely, choosing $p_{ej}=(1+g_e)/2$ for every reference realizes each vector in the box, as shown by `realize`. A shared parametric model may reach a smaller set.

## The best direction and its cost

Define alignment with a forecast $q$ as $L_q(z)=z_y-\sum_i q_i z_i$. Its largest possible value over these changes is

$$
B(q)=\sum_e |L_q(A_e)| .
$$

Each term $g_e L_q(A_e)$ is bounded by the absolute value. Choosing its sign independently attains the bound. Ties receive zero. See `upper`, `signs_allowed` and `attained`.

For a change $x$, let $Z_x=\sum_i P_i e^{x_i}$ and $q_x(i)=P_i e^{x_i}/Z_x$. The actual saving in log loss is

$$
F(x)=\log q_x(y)-\log P_y=x_y-\log Z_x
    =L_P(x)-D_{\mathrm{KL}}(P\Vert q_x).
$$

The gain is the useful directional component less the cost of moving the forecast. In particular $F(d)\le B(P)$. Theorems `log_gain`, `decomposition`, `divergence_nonneg` and `initial` establish these statements. The sign choice maximizes alignment. A different change can maximize the actual log saving.

## A tighter upper bound from any trial change

For any trial $x$ and allowed $d$,

$$
F(d)\le F(x)+L_{q_x}(d)-L_{q_x}(x)
     \le F(x)+B(q_x)-L_{q_x}(x).
$$

The proof uses $1+u\le e^u$ with $u_i=\log q_d(i)-\log q_x(i)$. Multiply by $q_x(i)$ and sum. Both distributions have unit mass, so $\sum_i q_x(i)u_i\le0$. Rearranging gives the first inequality. The support function gives the second. This establishes the tangent bound directly from the exponential inequality, with no smoothness or optimizer assumptions. See `normalized`, `shifted`, `gap_nonpos`, `tangent`, `ceiling` and `assignment_ceiling`.

A feasible trial supplies a lower bound through $F(x)$. Keep the largest feasible gain and the smallest tangent upper bound seen across trials. At a feasible trial with $L_{q_x}(x)=B(q_x)$ the gap vanishes, and `tight_at_alignment_maximum` gives global optimality. No claim about how quickly a procedure finds such a trial is needed.

## Connecting the statement to an evaluation

Compute each bracket separately for a fixed query and reader. Give unchanged positions zero gain. Sum the per-query bounds, divide by the total target count for nats per token, or divide by the total byte count times $\log 2$ for bits per byte. Nonnegative averaging across starts or sites preserves the inequalities. These calculations use the correct label and describe headroom under fixed constraints. A different gain scale, a changed lookup rule or an update that can shift the mean of a cell needs its own bound.

The formal result starts from finite directions and normalized weights. It proves exact real inequalities. The mapping of a concrete dataset to directions, coverage, floating-point evaluation, optimizer implementation and statistical transfer remain separate empirical checks.

## Verification

Use Lean 4.23.0 with Mathlib v4.23.0 and its dependencies built. From a configured Mathlib project, invoke [proof.sh](proof.sh) through `lake env bash`, or run `bash proof.sh` with the same environment already active. The script optionally accepts the Lean executable in `LEAN_BIN`. It treats warnings as errors and checks every theorem name against its axiom report. All 21 declarations in the audit use only propext, Classical.choice and Quot.sound.
