# What can mixing change if it adds no information?

Consider a decoder that sees a sequence of vectors. In the fixed two-piece control, subtract the known position vector and undo the known normalization. Write R for the shift by 38 coordinates. The first three vectors are

    y₀ = x₀
    y₁ = x₁ + R(x₀)
    y₂ = x₂ + R(x₁)

The original sequence can be read back one token at a time. Recover x₀ directly. Subtract R(x₀) from y₁ to get x₁. Then subtract R(x₁) from y₂. This induction works for every prefix. Even an arbitrary deterministic R works.

## A statistical consequence

Fix the embedding table. On finite data distributions let X and Y be the raw and mixed embedding prefixes and let T be the next token. Each possible raw prefix maps to a distinct mixed prefix. The events conditioning on corresponding prefixes coincide, so the conditional probabilities of T agree. Summing their entropies against the same masses gives

    H(T | X) = H(T | Y).

This consequence uses the verified inverse and the definition of conditional entropy. The entropy calculation itself is a paper argument. The comparison is between two ways of presenting the **same** embedding table. Separately trained tables may differ.

For any predictive distribution q with full support, substituting log p minus log p into expected log loss gives

    E[−log q(T | Y)] = H(T | Y) + E_Y KL(p(· | Y) ‖ q(· | Y)).

A restricted reader may approximate the conditional law differently after mixing. For example, a readout that sees only the last position can respond to the previous piece directly. A reader of the full raw prefix has to learn how to bring that piece forward. A difference in held loss alone cannot separate optimization, approximation and finite-sample effects.

## Limits of the inverse

Let eₙ be a scalar recovery error along one path of coordinates through the shifts. If the first error and each injected error eₙ₊₁ + eₙ have magnitude at most b, then |eₙ| ≤ (n+1)b. Alternating injected errors of size b attain that rate. This is a sensitivity statement about decoding the representation, not a claim that the trained network computes this inverse.

[Lean source](Local.lean) and [axiom audit](proof.log) check reconstruction, equality from matching prefixes, preservation of decisions and the scalar error bound. These results assume exact group operations after reversing known scaling. They do not cover finite precision reconstruction, learned attention weights, or the data-dependent fragment mask. In particular, one cannot assume a decoder observes that mask separately.
