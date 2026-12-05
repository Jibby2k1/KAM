# Frozen Bayesian cache reliability on three new OpenStax books

The retrospective Government/History pilot chose a two-state expert
filter with transition probabilities 0.04 into the cache-heavy
state and 0.10 out, and expert mixture weights 0 and 0.75.
Freeze these values and the initial stationary weight 2/7.
No new source data enters training or calibration. Keep all three
published training exposures and lexical retrieval parameters.
Refit the previous stateless and causal discounted-trace gates
on the original development tape using bounded SLSQP and
the same objectives. Freeze every resulting coefficient and
state reset before scoring fresh books.

Hold out Introduction to Philosophy 2e, Writing Guide, and
Principles of Economics 3e as separately reported domains.
Extract prose in publisher collection order with the established
chapter preparation. Remove normalized paragraphs duplicated
between new books or present in any of the four previous books.
Refuse shared exact scored windows against any prior split or
between books. Select the same 64 hashed windows per chapter
as previously, retaining the release prose and ordinary
next-byte labels. Use the same 4,096-byte lexical cache tape
builder. No book provides calibration.

Compare frozen count, count-plus-short-cache, fixed long cache,
converged stateless and discounted recurrent gates, and the
locked Bayesian policy. Add three diagnostics with all expert
probabilities frozen: keep the stationary trust unchanged,
update posterior trust without switching at the same initial
weight, and score the causal Bayesian predictor after permuting
only far candidate values. Both experts see exactly the same
prefix regardless of gate. The backup predictor floor is the
same 25% of the count distribution in the cache-heavy expert.
Bayesian, no-switch and discounted-trace states reset at the
same 128-target window boundary.

To advance the locked Bayesian rule, require at least 0.005
nats/byte improvement over both converged adaptive gate
comparators, with chapter-bootstrap lower interval above zero
and positive gains in all three seeds, on every held book.
Report independent book domains separately and use no
book-population claim. Report proper score and matched-sham
gains for every selected byte, plus the subset with two
different proposed far continuations. The predictive update
must reproduce explicit hidden-path enumeration on a short
fixture and agree with a separate log-domain forward replay.
