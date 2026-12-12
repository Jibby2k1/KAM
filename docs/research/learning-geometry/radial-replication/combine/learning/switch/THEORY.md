# Changing the score at fixed keys

The dot product sees only the component of a key parallel to the query. Hold that component fixed and move the key sideways. A radial score also sees the growing distance. In this example, the query is (2, 0), key B is (1, 0) and key A is (2, h). The two distances coincide at h = 1, yet dot assigns A about 80.4% throughout.

![A geometric example of the divergence identity](tilt.png)

Let p be dot attention over the allowed positions for a single query. The penalty at key i is its squared norm divided by twice the square root of head dimension. Call this number aᵢ. At the same query and keys, radial attention r satisfies

$$ r_i = p_i e^{c-a_i}, \qquad c=-\log\sum_i p_i e^{-a_i}. $$

This follows by expanding squared distance and dropping the common query term. The log ratio is aᵢ − c. Averaging it under p gives the forward KL. Negating and averaging under r gives the reverse KL. The normalizer cancels when we add them.

$$D(p\Vert r)+D(r\Vert p) = E_p[a] - E_r[a] \ge 0.$$

So the amount by which radial scoring lowers expected penalty is exactly the symmetric divergence, defined here as a sum. This is an identity in nats for the distribution over keys. It is not a bound on answer loss. A change in block one also changes the states reaching block two, so this fixed-input identity cannot be applied directly to the difference between two separately trained models.

The [Lean development](Tilt.lean) assumes positive normalized finite distributions related by the stated exponential factor. It proves the log ratio, one-way and symmetric formulas, nonnegativity and the expected-penalty inequality. The common support excludes masked entries. [Axiom audit](proof.log) · [Numerical example](tilt.py) · [Checks](tilt.log). The plotted example is analytic. It does not use learned weights.
