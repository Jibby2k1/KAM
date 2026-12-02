# Center–direction factorial for paired retrieval scores

For two scores on the same key inventory, write $c=(s_1+s_2)/2$ and $d=(s_1-s_2)/2$. The exact reconstruction is $(c+d,c-d)$. For a demanded oriented comparison $(a,b)$, the two answer-dependent margins are $d(a)-d(b) + c(a)-c(b)$ and $d(a)-d(b) - c(a)+c(b)$. Both are strictly positive precisely when $d(a)-d(b)>|c(a)-c(b)|$. The rule applies separately to every exclusive comparison. Any nonpositive directional gap prevents strict success for every replacement center. Reducing every absolute center contrast and increasing every oriented directional contrast preserves a strict success.

The matched four cells use center and direction fields from either checkpoint on the original key inventory. The diagonal cells recover their respective native scores. Center-only replacement changes the two margins by opposite amounts. Direction-only replacement changes the two margins by the same amount. The score-level contrasts ignore additive constants in each field.

For any finite cohort, the gains averaged over both possible swap orders sum to the native score or pass-rate difference. The factorial interaction is the difference between either swap’s two conditional effects. Both statements remain valid after averaging case-level tables. These are exact identities for interventions on score fields. Such interventions do not identify which training change produced the fields or which neural features mediate the change.

## Sharp interaction obstruction

A single comparison evaluates a scalar directional gap against a scalar center threshold. Its four binary cells cannot form a checkerboard and absolute factorial interaction is at most one. For any binary four-cell table absolute interaction is at most two. A mixed finite cohort has absolute mean interaction at most twice its size minus the number of certified single-comparison cases, divided by its size. No independence or common response assumption is needed for that deterministic bound.

Two comparisons sharing one rival key are enough to reach two. Choose center fields $(0,2,0)$ and $(2,0,0)$, and half-direction fields $(1,3,0)$ and $(3,1,0)$ on keys $a,b,r$. Demand both $(a,r)$ and $(b,r)$. The strict table in cell order $00,01,10,11$ is $(1,0,0,1)$. Each replacement alone destroys a pass at one anchor and restores one at the other. The two averaged contributions and native change vanish while interaction reaches $+2$. Reversing the direction arm order gives $(0,1,1,0)$ and interaction $-2$. The Python fixture independently checks 6,561 exact rational one-comparison inputs, the two sharp cases and a mixed cohort attaining $3/2$. It also shows why strict evidence ordering and retrieval completeness require separate measures. A shared outsider can rise to top one for both queries without altering either exclusive margin.

## Scope and replay

E454 `TwinSharedBias.lean` gives the optimal unrestricted common-bias and finite minimum-gap characterization. E462 `TwinBiasError.lean` gives the exact two-query worst-margin formula under a supplied fixed estimate. This package specializes the shared score algebra to observed two-checkpoint factorial cells and proves the distinct interaction obstruction. It uses real arithmetic, one common key inventory, paired fields and strict comparisons. It contains no benchmark labels, scores, fitted parameters or model runs.

Run with Lean 4.23.0, Mathlib 4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, its local compiled cache, and Python 3.10 or later. The replay compiles with warnings treated as errors, checks `#print axioms` over all 20 theorems against the standard `propext`, `Classical.choice` and `Quot.sound` closure, and independently replays the exact rational fixture.

```sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
```
