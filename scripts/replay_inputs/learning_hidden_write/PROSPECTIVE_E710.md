# E710 · What does gradient training learn from a hidden write offset?

This generated experiment moves from feasible rank-sign versions to a
fully specified optimizer on two shared additive score coordinates.
The coordinate system, score unit, readout scale, candidate features,
exposure, optimizer, and initialization are fixed across the matched
observation arms. No feature encoder is trained.

## Frozen worlds and observations

Use all 64 teacher worlds from the Cartesian product of
\(\{-7/8,-5/8,-3/8,-1/8,1/8,3/8,5/8,7/8\}\) with itself. Each has
two additive shared scores \(\theta_1,\theta_2\). They lie in the
common prior \([-1,1]^2\). These are newly constructed worlds and
never use E705/E709's labels or scoring cohorts.

There are two disjoint physical four-key gadgets, one loading each
coordinate. The X logits are \(32+\theta_i,-32+\theta_i\) and the
Y logits are \(-32,32\). Default pairings yield thresholds \(-64,+64\)
and the same two strict outcomes in every world. Crossed pairings yield
threshold zero twice, exposing the sign of \(\theta_i\). Compare both
gadgets default, novelty on the task coordinate with only its gadget
crossed, and the matched nuisance control with only its gadget crossed.
Each arm has four strict training comparisons, eight individual key
appearances, and unchanged per-key scores and coordinate loadings.
The two active arms have exactly one crossed gadget. Training receives
only the four comparison signs with their public score features.

Freeze training steps 0, 1, 2, 4, 8, 16, 32 and the independently
established limiting point. The primary loss is the mean of half the
squared unit-margin hinge plus \(\lambda\|\hat\theta\|^2/2\),
\(\lambda=1/2\). Use full-batch gradient descent from zero with step
\(\eta=1/2\). Report the exact parameter norm, training strict rank
accuracy, the number of zero hinge terms, and task/nuisance held
errors. Verify the closed form against a separate literal per-comparison
gradient replay of every update. A clock measurement has no inferential
status.

## Held readout and loss controls

Reserve held two-group indicator writes with new distinct carriers,
contrasts \(\theta_1\) and \(\theta_2\), and fixed equal scoring units.
Use neutral logit \(b=0\) for primary task squared error and write
probability error. Include held shifts \(b=-1/2,+1/2\) descriptively,
with the same shift on teacher and learner. The group write is
\(\sigma(b+\theta_i)\). A separate high-gap held ordering uses
\(b=-2\); its winner is invariant over the declared prior. A rank sign
here carries no extra training signal. Report exact score-coordinate
MSE and rigorous outward write-probability squared-error bounds.
Uniform averaging weights all 64 worlds equally.

The primary comparison is task crossing versus nuisance crossing at
age 32 and the limiting point, with exact task MSE, matched per-world
parameter norms, and strict-rank parity. The default arm anchors what
the uninformative observations learn. Report whether the task crossing
also leaves the nuisance readout unchanged. Compute the best attainable
uniform finite-world MSE conditional on only each arm's observed
training signs. This establishes an information floor for any fixed
deterministic fit to those observations.

Use two separately frozen loss controls on the same tapes, optimizer
rate and fixed held readout. First reduce hinge margin to \(1/2\),
preserving other coefficients. Second use mean logistic loss with the
same ridge and step. Its active scalar update must be checked by an
independent higher-precision literal gradient replay, with exact
outward rational enclosures for the original recurrence and its limit.
Prove invariant zero for inactive coordinates and distinguish
ordinary rank resolution from recovery of the teacher's magnitude.
No loss setting will be selected on held outcomes.

This is a paired, exact finite example of learning in a declared
score family. Matched rank accuracy and induction across this setting
do not establish a natural task or architecture-level generalization
effect.
