# When query-conditioned values still lose record binding

Fix the query and address weights \(a_i\), and use shared real-linear maps \(B,U\). Multiplication by the fixed vector \(h=Aq\) defines the linear map \(D_h(w)=h\odot w\). Hence \(U D_h B\) carries finite weighted sums to weighted sums:
\[
 \sum_i a_i U[(Aq)\odot(Bv_i)]
 =U\left[(Aq)\odot B\left(\sum_i a_i v_i\right)\right].
\]
This holds for any fixed real weights. A post-pool read can use the query and the aggregate, but any two record banks with the same pooled value and query provide identical inputs.

## Two same-pool worlds

Let both address weights be \(1/2\). Give the first record key factor \(+1\) and the second \(-1\). The target is the existing payload of the positive-key record.

| World | Positive-key payload | Negative-key payload | Pooled payload | Key–value moment | Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | \(+1\) | \(-1\) | \(0\) | \(+1\) | \(+1\) |
| Swap | \(-1\) | \(+1\) | \(0\) | \(-1\) | \(-1\) |

The scalar fixture can come from nonzero dot routing. Use \(q=(1,0)\), raw keys \(k_+=(0,1)\), \(k_-=(0,-1)\), and a tie resolved by equal softmax weights. Let \(Aq\) select the first query coordinate and \(Ck\) the second key coordinate. The scored keys and query are fixed across the payload swap. With scalar identity \(B,U\), the class \(\sum_i a_i(Ck_i)\odot(Bv_i)\) distinguishes the worlds exactly. Even an arbitrary shared value-only nonlinearity applied before pooling collides on this fixture because the payload multiset and both equal weights stay the same.

For a general shared pair of record factors \(c_+,c_-\), the weighted moment in this fixture is \((c_+-c_-)\,v_+/2\). The binding survives precisely when the factor distinguishes the two slots. More generally, with arbitrary values in a real vector space and fixed linear per-record maps \(T_i\), the weighted write \(\sum_i a_i T_i v_i\) factors through the ordinary pool for every allowed value bank exactly when all active maps \(T_i\) agree. If \(a_i,a_j\ne0\) and two maps differ, choose a vector \(u\) on which they differ and change their values by \(u/a_i\) and \(-u/a_j\). The pool does not change, while the write moves by \(T_i u-T_j u\). This last general criterion is a direct algebraic observation.

## Other carriers and empirical scope

- **Key norm.** The signed keys in the fixture have equal norms, so any norm-only slot factor is constant. An alternative pair with norms 1 and 2 yields a squared-norm moment of \(-3v_+/2\), and a fixed decoder recovers \(v_+\). Thus key magnitude is a genuine competing carrier where magnitudes differ.
- **Ordered slots.** The ordered pair \((a_+v_+,a_-v_-)\) retains the binding, with \(2\operatorname{fst}\) as a fixed decoder here. A parameter-matched model comparison should separately account for the slot identities and retained representation width. The ordered scalar fixture preserves two coordinates, while the signed moment uses one.
- **Condition.** The obstruction applies to frozen route probabilities and a common linear value map followed by query modulation. Changing weights, embedding the binding into the original values, allowing a record-dependent value map, or retaining separate slots changes the available information. The example measures mathematical representability. It supplies no native performance, transfer, or optimization finding.

## Verification

Lean 4.23.0 checks nine statements with warnings as errors. The exact audit lists only `propext`, `Classical.choice` and `Quot.sound`. Run `sh check.sh /path/to/built/mathlib /absolute/path/to/lean` to check the proof and compare the audit.
