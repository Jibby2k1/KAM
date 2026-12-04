# Three feature levels rule out an affine log tilt

Let \(x<y<z\) be three values of a scalar feature and let \(f(t)=\log(1+\beta(t-\mu))\), with nonzero \(\beta\) and positive factors. Write \(y=ax+bz\), where \(a=(z-y)/(z-x)\), \(b=(y-x)/(z-x)\), and \(a+b=1\). The affine mass factor at \(y\) is the same weighted average of the two endpoint factors. Those factors are different, so strict concavity of the logarithm gives a positive gap \(\gamma=f(y)-af(x)-bf(z)\). An affine score shift has zero gap at these levels, even with a freely chosen common intercept. [Lean proof](ThreeLevelLogTilt.lean)

The smallest possible maximum absolute score error over the three levels is \(\gamma/2\). Any affine approximation has residuals with the same gap, which is at most twice the largest absolute residual. Raising the line through the two endpoint log scores by \(\gamma/2\) attains the bound. The errors at the three levels are \(-\gamma/2,+\gamma/2,-\gamma/2\).

For the checked example \(x=0,y=1,z=3,\mu=5/4,\beta=1/2\), the scores are \(\log(3/8),\log(7/8),\log(15/8)\). Their chord gap is positive, and the exact optimal error is about \(0.1554\) log-score units. [Original three-value finite tilt](../formal/README.md)

The result concerns the score span of a constant and the given feature. Equal fixed-bank probabilities permit only a common score shift. A richer key-score span may realize the tilt, and a value map can send different probability rows to the same readout. [Common-shift theorem](../../../../docs/research/LogSoftmaxOscillation.lean)

Run the audit with Lean 4.23.0 and a built Mathlib v4.23.0 checkout at 37df177aaa770670452312393d4e84aaad56e7b6.

~~~sh
sh scripts/replay_inputs/centered_linear_mass_tilt/three_level/check.sh /path/to/mathlib /path/to/lean
~~~

Nine statements compile with warnings as errors. The exact audit lists propext, Classical.choice and Quot.sound. [Axiom audit](lean-axioms.txt)
