# What the training loss already rewards in a complete quartet

For four gold-oriented margins $g_{ab}=t-cab-rb-sa$ with balanced signs $a,b\in\{-1,+1\}$, the average margin is exactly $t$. The three other terms are mutually orthogonal across those four views, so the average squared deviation from any target $z$ is

$$\frac14\sum_{a,b}(g_{ab}-z)^2=(t-z)^2+c^2+r^2+s^2.$$

At a fixed interaction $t$, an average convex loss is smallest when the four margins coincide. Apply the midpoint inequality to each pair, then apply it to the two pair means. Strict midpoint convexity gives equality exactly when $c=r=s=0$. This spells out what ordinary pointwise training already rewards when it sees complete balanced quartets. [Lean source](QuartetObjective.lean) · [Compiler audit](quartet-objective-lean-audit.txt)

Write $\ell(g)=\log(1+e^{-g})$. The registered experiment compares $\frac14\sum_i\ell(g_i)$ with $\log(1+\frac14\sum_i e^{-g_i})$. The second is logistic loss applied to a smooth minimum of the four margins. The objectives and their gradients coincide at equal margins. When a corner falls behind, the joint objective puts relatively more gradient on it. Both optimize on the same examples, model, initial weights and update count. The formal inequalities describe fixed scores. The training experiment measures the resulting learning dynamics, including performance under nuisance. [Frozen matched training protocol](../../scripts/replay_inputs/query_curvature_learning_dynamics/JOINT_MARGIN_PROTOCOL.md) · [Strict ranking threshold](QUARTET_MARGIN.md)
