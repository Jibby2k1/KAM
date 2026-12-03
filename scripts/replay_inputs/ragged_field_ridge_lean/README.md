# Ridge identity completion on ragged field banks

A training example has an ordered query \(q=(a,b)\), a finite bank of distinct addresses, and one positive address \(q\) in that bank. The shared score is \(s(q,(r,c))=M_{ar}+M_{bc}\). Each example carries positive weight. The objective is full-bank softmax cross entropy plus a positive Frobenius ridge.

## Checked result

Perturbing \(M_{ij}\) changes an item score by the count of places where \(i\) is the query alias and \(j\) is the candidate label. This count is 0, 1 or 2, including the case where the same alias occurs in both fields. Lean differentiates the actual finite log-partition and loss. At a coordinate minimum, the ridge term equals the weighted softmax mean of gold count minus candidate count. For a finite matrix, Lean also checks the exact relation to the full objective and derives these equations at any global minimizer.

- A diagonal is nonnegative. It is positive exactly when some fit query uses that alias and some candidate in its bank differs at that same field. Call this an activated alias.
- A cross entry is nonpositive. It is strictly negative exactly when that cross mapping occurs in an eligible fit candidate. The matched target contributes zero to a cross entry.
- An alias with no activating comparison has an entirely zero row. It may have appeared in every fit query for its role.

It follows that the exact tie criterion on any scoring bank is agreement with the target at every activated field. Each rival must differ at an activated field to ensure unique retrieval. With two activated aliases, every distinct address loses. One activated alias can suffice if all rivals differ on that field. A physical slot with the same visible address as the target ties even when both aliases are activated. The generated training module indexes distinct address pairs. The held theorem separately allows arbitrary slot IDs and an address map.

## One additional comparison

Use query \((A,B)\) first with training bank \(\{(A,B),(A,A)\}\). Only \(B\) activates even though both aliases occur. In held bank \(\{(A,B),(A,A),(B,B)\}\), the target beats \((A,A)\) and ties \((B,B)\). The held bank has active hole \((B,A)\). Add training bank \(\{(A,B),(B,B)\}\). Now \(A\) activates and the target beats both rivals. Lean checks the activation and retrieval claims at stationarity. The generated checker verifies before and after stationary matrices at the same exact positive ridge using units \((\log 2)/2\).

The checker also verifies an exact stationary matrix for a *single ragged training bank* consisting of the same three cells. Its joint probabilities are \(1/2,1/4,1/4\); the selected row/column indicator covariance is \(-1/16\). Both aliases activate and retrieve strictly. Thus E648's mixed curvature on ragged banks and E646's ridge sign completion can coexist. E646 derived the signs by Cartesian factorization. Here the score-use count argument applies to every admissible inventory.

The proof holds for exact stationary points and preserves only the stated additive, matched-identity, positive-ridge setting. Existence, finite-precision margin floors, fitted encoder behavior and native parsing are outside this package. The replay uses generated arithmetic only.

## Verification

Use Lean 4.23.0, built Mathlib v4.23.0 at 37df177aaa770670452312393d4e84aaad56e7b6 and Python 3.10 or later.

    ./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3

The replay audits all 24 public theorems against standard axioms. It compares 128 finite coordinate derivatives with an independent exact partition interpolation and checks 32,768 bank/activation combinations. Four exact positive-ridge witnesses cover the before/after change, a ragged training bank and repeated use of a shared coordinate.
