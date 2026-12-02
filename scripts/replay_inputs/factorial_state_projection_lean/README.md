# E052 · Closest four-view edit that removes an interaction

At one fixed residual-stream coordinate write the four states as `(x₀₀, x₀₁, x₁₀, x₁₁)`. The signed interaction coefficient is `δ = (x₀₀ − x₀₁ − x₁₀ + x₁₁) / 4`. Subtract δ from the two diagonal states and add it to the other two. The mean and both main-effect coefficients stay fixed. The interaction becomes zero.

The same construction can set the interaction to any target. The squared distance to each state with the required coefficient equals the squared distance to this edit plus the squared distance from the edit to that state. This makes the edit uniquely closest. The identity holds coordinate by coordinate, so it also holds after summing the squared distances of a finite hidden state. If only the joint corner is changed to erase the interaction, its squared cost is four times that of the symmetric edit and its mean and two main effects change.

An equal-cost comparison moves the interaction coefficient in an orthogonal direction. On each adjacent pair of hidden coordinates `(u, v)`, subtract its fixed ninety-degree rotation `(−v, u)`. Its squared edit cost equals the cost of removal, and the component along the original interaction stays unchanged. The control alters the total interaction by adding an orthogonal component. Different output responses can depend on direction.

Nearest rounding can reintroduce an interaction. The magnitude of the coefficient error at a coordinate is at most the mean of the four absolute view errors. The proof holds for any rounding rule with those error bounds. The experiment must measure BF16 errors, compare the achieved edits, and score the downstream continuation separately.

## Replay

Use Lean 4.23.0 and a built Mathlib checkout at `37df177aaa770670452312393d4e84aaad56e7b6`. The independent exact-rational fixture checks **50,625** closest-state comparisons, **1,875** rounding bounds and **625** rotated shams.

```sh
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake python3.11
```
