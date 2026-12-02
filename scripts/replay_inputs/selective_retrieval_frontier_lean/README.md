# Finite observation and selective retrieval

A retrieval observation is the entire carrier visible to a decision rule, including the candidate inventory if it is observable. In a finite model let a carrier have nonnegative mass w and conditional posterior p(j) over possible correct addresses. Its purity is the largest p(j) over feasible addresses. Choosing the maximizing address attains the correct mass w × purity. A randomized mixture of addresses cannot improve it.

If a coarse observation merges several finer carriers, it must share one answer across them. The fine-to-coarse gain is the sum, over finer carriers, of their mass times the loss from using the shared coarse action. The gain is zero exactly when that action is also a maximizing address on every positive-mass fine carrier. Ties are allowed. This makes precise which new information can help a particular retrieval target.

Choose an acceptance probability a in [0,1] for each carrier. Correct mass is the sum of w × purity × a, and coverage is the sum of w × a. For any real threshold t, the correct mass at coverage c is bounded above by

    t c + Σ w max(purity − t, 0).

Accept all pure carriers above t and none below. If c lies between the mass above t and the mass at or above t, accept the tied mass at rate (c − above) / tie. This attains the bound and maximizes conditional accuracy when c is positive. A threshold interval of zero tied mass also works when c equals its above mass. The same bound applies to a policy that randomizes both acceptance and its chosen address.

This is an oracle envelope under a specified finite population and a fixed feasible address vocabulary. A fitted likelihood, embedding distance or logit gap need not estimate these posteriors. A unique feature vector per empirical item can make the empirical envelope vacuous for unseen carriers. Use repeated, provenance-controlled observation collisions or a structural experiment to make the diagnostic informative. Expected randomized coverage and an exact deterministic capacity constraint are distinct. The fixture exhibits a deterministic gap at the same coverage.

The underlying ideas come from statistical decision and rejection theory. The useful role here is a machine-checked reference for separating carrier loss, selective addressing and downstream evaluation. [Blackwell's comparison of experiments](https://digicoll.lib.berkeley.edu/record/112749) · [Chow's rejection rule](https://doi.org/10.1109/TIT.1970.1054406)

## Replay

Use Lean 4.23.0 and a built Mathlib v4.23.0 checkout pinned to 37df177aaa770670452312393d4e84aaad56e7b6. Run check.sh with the Mathlib directory, Lean executable and a Python 3.10+ executable. The check compiles both files under warnings-as-errors, compares all 17 axiom reports and independently replays 4,350 exact coverage cases and 13,122 coarse decision cases. [Axiom report](lean-audit.txt) · [Exact rational receipt](exact-fixture.safe.json)
