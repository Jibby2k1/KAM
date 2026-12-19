# How the loss enclosures work

The real-valued inequalities are in the accompanying Lean proofs. The implementation fixes the CPU's rounded binary64 logits and the token IDs as inputs. We enclose losses for those numbers interpreted as real scores. Training, numerical linear algebra, code generation and the interval program have not been verified in Lean.

## Feasible table

The iterative calculation uses only observed labels. It repeatedly corrects the columns of a softmax table to approach the observed token counts, then normalizes rows. It stops when every positive target has absolute log marginal error below 1e−11. The solver only proposes a table. The bounds remain valid without a convergence-rate theorem.

Each row has a budget of 2³⁴ integer units. We scale the proposal by 1−2⁻²⁸, round cells down in units, require nonnegative row and column deficits, then fill them by advancing through the remaining columns. We check every integer row sum and every column count exactly, once in C++ and again in NumPy. The largest row repair was 1,081 units. Unobserved labels receive exactly zero. The repaired table supplies the entropy lower bound. The upper bound uses an actual dyadic bias on the observed support. Equality of infima justifies this restriction, even though a finite bias may never achieve the infimum in the full vocabulary.

## Directed arithmetic

* Logits lie within ±256. Multiply by 2¹⁵ exactly and round down. Each resulting interval spans one grid unit. The upper candidate uses an integer bias in the same units. To bound a row log loss, enclose its log normalizer and subtract the target using opposite endpoints. For the dual term use the lower logits under the nonnegative table and upper logits for observed targets.
* Tabulate natural logs with units 2⁻³². For an integer mass or sum, remove its binary exponent exactly. Round its mantissa down or up to multiples of 2⁻¹⁵ in [1,2]. For a grid point x use the 12 terms through power 23 of twice the inverse hyperbolic tangent series at (x−1)/(x+1), whose argument is at most 1/3. Integer floors give a lower bound. Adding 13 units covers each discarded fraction and the tail, bounded by 2·(1/3)²⁵·(9/8)/25. Handle the sign of the exponent when multiplying the log 2 interval. Zero entropy contributions are skipped.
* After subtracting the row maximum, exponentials lie in [0,1]. For a negative step of size 2⁻¹⁵, alternating Taylor polynomials of degrees three and two give lower and upper factors. Iterate using downward and upward integer rounding at 2⁻⁴⁴ precision. For arguments below −40, use zero and the upper bound at −40. Each sum has at most 4,096 terms. Sums, shifts and checked mantissas fit signed 64-bit integers. Weighted dual totals use signed 128-bit integers. The final division for the lower bound rounds down even for negative values.
* Totals are in units of 2⁻³² nats. For differences subtract the opposite endpoints first, then divide by the byte count and the appropriate directed endpoint of log 2 using rational arithmetic. Decimal endpoint strings round outward to nine places. Ratios with negative numerators require reversing the choice of divisor. The numerical widths do not describe sampling uncertainty.

## Checks and replay

The implementation uses bounds.py, bounded.cpp and smoke.py. Run the smoke test with Python, NumPy and clang++ on macOS. The C ABI takes contiguous binary64 scores and signed 64-bit labels, shifts or masses. Pass an input matrix to the fixed loss function with integer shifts in 2⁻¹⁵ units. A shift equal to the minimum signed integer excludes that column from the upper candidate, provided every target remains active. The dual function completes a proposed integer table in place. Always keep Python assertions enabled.

An independent checker covered all 32,769 logarithm and 1,310,721 exponential entries and compared 24 constructed dual witnesses and 72 fixed-loss cases to independent rational calculations. Our smoke test also checked zero-count labels, singleton support and constant predictors. Separate prediction replay enclosed all 84 independently calculated optima. The largest interval for a loss difference was below .0000841 bit per byte. These checks complement the mathematical proof. The finite model data themselves are needed to regenerate the full witnesses.
