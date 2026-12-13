# What does one bit of trust buy?

A and C agree at the first position because the centered correction starts at zero. Suppose the odds predictor A and the centered predictor C then assign probabilities 0.2 and 0.8 to the next observed token. Starting with equal weights gives that token probability 0.5. Once we see the token, C's weight rises to 0.8. If both models give the same respective probabilities again on the next outcome, the mixture assigns it 0.68. The conditional probability of this pair is $0.5 \times 0.68 = 0.34$, exactly the mean of $0.2^2$ and $0.8^2$. A fresh 50/50 blend at every token would give $0.25$.

## Why only past observations are needed

Let $a_i,c_i>0$ be the probabilities assigned to the realized outcome at position $i$, starting from zero. Define $A_i=\prod_{j<i}a_j$ and $C_i=\prod_{j<i}c_j$, initially both one. Compute the weight $w_i=C_i/(A_i+C_i)$ before observing outcome $i$. Use it for the whole next-token distribution. For the token that occurs, the assigned probability and subsequent update are

$$
m_i=(1-w_i)a_i+w_i c_i=\frac{A_{i+1}+C_{i+1}}{A_i+C_i},
\qquad
w_{i+1}=\frac{w_i c_i}{m_i}.
$$

If A and C share the same conditional probability for the token inside its group, this positive factor cancels in the weight. Observing whether the token belongs to the rare group supplies the entire update. In software, one can accumulate log odds by adding $\log c_i-\log a_i$ after each observation.

## The cost of resetting

The product telescopes, so the online mixture gives every realized sequence at least half the likelihood of the better fixed expert on that document.

$$
\prod_{i<n}m_i=\frac{A_n+C_n}{2}\ge\frac{\max(A_n,C_n)}{2}.
$$

Taking negative natural logarithms charges at most $\log 2$ nats, or one bit, above the smaller cumulative loss. Resetting across $d$ documents with $B>0$ total scored bytes gives an overhead of at most $d/B$ bits per byte against an oracle that picks the better expert separately for each document. Short documents make this bound more expensive per byte. A stream that carries weights across all documents pays only one bit against a weaker oracle with a single choice for the stream.

[Posterior.lean](Posterior.lean) proves the strict-prefix dependence of the weight, its update, the common-factor cancellation, the sequence identity and the log-loss bounds with and without resets. The [compiler and axiom audit](posterior.log) covers 13 statements under Lean 4.23.0 with warnings treated as errors. The proof assumes positive real inputs. It leaves floating-point accuracy, the causal construction of the two experts and any improvement over a static blend to empirical checks.
