# How much memory wins all four edits?

A reader can improve the odds in every view and still lose the hardest one. Consider a token the matching rule selects and its rival, the foil. Let $u=p_{\rm foil}-p_{\rm selected}$ be the decoder’s deficit and $d=M_{\rm selected}-M_{\rm foil}>0$ the memory advantage. Use full-vocabulary probabilities. Renormalizing the two candidates before mixing can change the result.

With memory share $0\le a\le1$, the selected token wins strictly when

$$a d > (1-a) u.$$

For $a>0$, solve for the share in each view and retain the largest cutoff.

$$t_i=\frac{\max(0,u_i)}{\max(0,u_i)+d_i},\qquad T=\max_{i=1,\ldots,4}t_i.$$

**For a positive share, all four views win exactly when $a>T$.** A positive cutoff gives a tie at equality in a hardest view. If $T=0$, every positive share works. Zero itself works only if every bare deficit is strictly negative. A bare tie fails. Thus $T$ is an infimum and can be unattained. The nearby sham views play no role in this score.

## An unchanged decoder can still block the reader

Suppose the same decoder distribution $p$ and one-token copy distribution $C$ apply to every view. Memory gives half its mass to $C$ and half to a one-hot vote for the selected token. Before the one-hot vote, the common difference between V and W is

$$b=(1-a)\big(p(V)-p(W)\big)+\tfrac a2\big(C(V)-C(W)\big).$$

The vote adds $a/2$ to this difference twice and subtracts $a/2$ twice. All four win exactly if $|b|<a/2$. With equal copy counts and the study’s 30% share, this means $|p(V)-p(W)|<3/14$. For example, a fixed decoder favoring V by 0.25 creates a common difference of 0.175. The 0.15 vote for W then leaves V ahead by 0.025 on both W views.

[Lean source](ReaderThreshold.lean) · [Compiler and axiom audit](ReaderThreshold.audit)

The proof covers exact real arithmetic and strict pairwise decisions. It assumes the reader advantage and the specified edit pattern. It establishes neither the frequency of failures in text nor how the decoder learned its preferences. Averaging the decoder across four edits is an offline diagnostic. The threshold does not choose a new operating weight.
