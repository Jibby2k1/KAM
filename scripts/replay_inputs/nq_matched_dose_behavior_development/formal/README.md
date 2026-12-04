# What a finite dose can tell us about a local response

Let \(x\) be the displacement from a fixed recipient and let \(F(x)\) be its answer score. The experiment measures \(F\) at stock and at the actual represented edits. Its contrasts describe changes at those finite edits. To interpret the result as an infinitesimal slope at stock requires more information about \(F\) near zero.

Suppose the tested edits have positive lengths \(r\) in a finite set \(R\). For any continuous linear form \(\ell\), consider the polynomial correction

\[
P(x)=\ell(x)\prod_{r\in R}\left(1-\frac{\|x\|^2}{r^2}\right).
\]

At stock, \(\ell(0)=0\). At any point on a tested sphere, the corresponding factor is zero. Yet the derivative at stock is exactly \(\ell\), since the product equals one there. Adding this correction preserves the observed scores and permits any derivative at stock. The proof covers all directions at each tested radius, including controls with the same represented displacement. A separate theorem gives the same construction for strictly negative smooth scores.

The exercise concerns smooth real-valued extensions of finitely many observations. Native BF16 runs use discrete represented inputs. A derivative of a specific smooth model or a verified bound on how its slope varies can supply the extra structure. The fixed-recipient experiment continues to identify its paired score differences at the measured inputs. [Lean proof](FiniteDoseIdentifiability.lean) · [Local response certificates](../../suffix_write_response/formal/README.md)

To reproduce the verification with Lean 4.23.0 and Mathlib v4.23.0, pass the Mathlib checkout and Lean executable to check.sh. The audit for all eight statements lists only the standard axioms propext, Classical.choice and Quot.sound. [Axiom audit](lean-axioms.txt)
