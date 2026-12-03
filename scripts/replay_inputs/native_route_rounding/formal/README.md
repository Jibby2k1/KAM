# Hard routing under score perturbation

For a fixed finite selected set \(S\), strict top-\(k\) membership means every selected score exceeds every excluded score. Suppose every score \(s_i\) can independently range over a nonempty closed interval \([L_i,U_i]\). Membership is strict throughout the box exactly when \(L_i>U_j\) for every \(i\in S,j\notin S\). Setting every selected score to its lower endpoint and every excluded score to its upper endpoint realizes all the worst signed gaps \(L_i-U_j\) at one feasible corner. A strict selection is unique among weak selections of the same size.

For weak membership replace \(>\) with \(\geq\). For a deterministic tie rule with lower unique ordinal winning, the exact condition is \(L_i>U_j\), or \(L_i=U_j\) and \(i\) has the earlier ordinal. At uniform radius \(\epsilon\) the strict condition becomes a nominal cross-cutoff gap greater than \(2\epsilon\). Equality admits a tie and an adverse ordinal can change membership. A correlated common shift can preserve the nominal gaps even when its enclosing independent box fails the test.

## Tied routes

Let \(C\) be the common supports, with payloads \(v_k\) and unnormalized positive weights \(w_k\). Consider inserting either \(i\) or \(j\), both outside \(C\), with the same weight \(w_i=w_j=w\). The normalized read over \(T\) is \(A_T=\sum_{k\in T}w_kv_k/\sum_{k\in T}w_k\). The common numerator terms and equal denominators give

\[
A_{C\cup\{i\}}-A_{C\cup\{j\}}
=\frac{w}{\sum_{k\in C}w_k+w}(v_i-v_j).
\]

The coefficient is positive, and the norm of the jump is that coefficient times the norm of the value contrast. An unchanged scalar gate multiplies the jump by the gate, and a shared additive residual cancels. The fixed-temperature softmax specialization uses \(w_k=\exp(s_k/\tau)\), so tied scores give exactly equal weights. Each nonempty fixed-route softmax is continuous in its scores. When two sides approach the same tied scores along these routes, their branch limits differ exactly when the exchanged payloads differ. Changing common scores, payloads or gates introduces additional terms.

## Scope and replay

This companion adds the exact interval criterion, stable tie rule and normalized branch jump to the earlier HardRead uniform sufficient bound and StrictTopKCertificate membership result. The theorems describe exact real arithmetic and give conditional tests for E725-style routing. They supply no estimated probability of a native route crossing or effect on downstream logits.

The independent Python fixture enumerates 216 interval boxes, 1,728 proposed selections and 10,368 stable ordinal checks. It also tests 256 rational tied swaps, including identical payloads and zero gates. One top-four control has common mass 9, tied mass 2 and payload difference 16. Its route writes approach \(2\) and \(54/11\), with exact jump \(32/11\).

Replay with Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11
```

The check verifies the source manifest, compiles all three modules with warnings as errors, audits the 16 theorem statements for standard axioms and reproduces the exact fixture receipt.
