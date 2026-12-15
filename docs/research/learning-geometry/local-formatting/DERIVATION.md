# When does remembering the run help?

At a standalone space, predict whether another one follows. We call the first space in a run phase one, and all later spaces phase two. A window begins with empty memory. For s previous repeats in n opportunities, the half-count rule gives probability

    p(s,n) = (s + ½) / (n + 1).

The phase model uses only opportunities from the current phase. Suppose the other phase had t repeats in m opportunities, m positive. Pooling both phases moves the estimate toward the other phase's raw frequency.

    p(s,n) − p(s+t,n+m) = m/(n+m+1) × [p(s,n) − t/m].

This is the price or benefit of keeping separate memories. When a repeat actually occurs, splitting helps precisely when the other phase's frequency falls below the current smoothed estimate. When the run ends, the comparison reverses. With no other observations the models agree.

For example, suppose the first space in the window was followed by another. At the second space, the pooled probability of another repeat rises to ¾. The phase model has never seen this phase and starts at ½ again. If the run ends now it gives the observed exit twice as much probability. If the run continues it gives the repeat only two thirds as much. The same context distinction can help on one style of text and hurt on another.

For a fixed stream of eligible decisions within a phase, exchanging a repeat and an exit leaves their joint probability unchanged. Multiplying the factors gives the probability of that particular ordered outcome stream,

    Γ(s+½) Γ(n−s+½) / [π Γ(n+1)].

We use this expression to audit every window. Reordering the underlying text could change which positions are eligible and which phase they belong to.

[Lean statements](Phase.lean) · [Axiom audit](Phase.log). These cover valid probabilities, the adjacent exchange identity, the difference formula and the repeat criterion. The gamma expression is a numerical audit outside that proof.
