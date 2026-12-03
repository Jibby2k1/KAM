# A fixed-key dot refit can miss the value even when its rank is right

Let the four shared keys be \(+e_1,-e_1,+e_2,-e_2\), with values \((1,0),(1,0),(0,1),(0,-1)\). A weighted read writes the x-axis mass \(s\) and signed y-axis mean \(b\). Every positive source row writes somewhere in \(0<s,\ |b|<1-s\). A dot-softmax over the frozen keys reaches precisely the subset where \(2s-1+b^2\ge0\). If \(a\) is the unobserved signed x-axis mean, equal opposite-key probability products are equivalent to \(a^2=2s-1+b^2\); any real solution satisfies \(|a|<s\) throughout this subset and gives four strictly positive probabilities. [12 checked statements](formal/README.md)

With metric \(\operatorname{diag}(2,1)\), the unit radial query \(e_2\) keeps the corresponding dot ranking and ties. Its two axis products have ratio \(e^{-1}\) and its x signed mean is zero. It writes approximately \((0.282158,0.546704)\), giving negative feasibility slack −0.136798. Among **all** free query choices on these same frozen keys, the minimum \(L^1\) value discrepancy is 0.068399. The minimum Euclidean discrepancy is 0.059642 in the stated feature units. A positive output gap here survives even when one refits query parameters directly for the head write. Width-two with freely changed keys can still suffice for those same outputs by using affine value coordinates as the keys. [Exact witness and outward intervals](generated.safe.json) · [Free-key value theorem](../value_span_moment/README.md)

![The radial write falls outside the curved reachable region for fixed keys](../../../docs/demo/media/fixed-dot-reachable-writes.png)

## Derive the closest writes

At a target below the parabola \(s=g(b)=(1-b^2)/2\), the \(L^1\) bound follows from the maximum change \(2|\Delta s|+2|\Delta b|\) of the feasibility slack inside the triangle. Moving only \(s\) until the slack is zero achieves equality. This is a checked theorem.

For the Euclidean distance, by symmetry assume \(b_0\ge0\). Below \(b_0\), moving toward \(b_0\) reduces horizontal distance and lowers the lower feasible \(s\). Above \(b_{\mathrm{cut}}=\sqrt{1-2s_0}\) horizontal distance already exceeds the distance to \((s_0,b_{\mathrm{cut}})\). On the intervening interval the minimum for fixed \(b\) sets \(s=g(b)\). Differentiating the squared distance with respect to \(b\) gives the monotone cubic
\[
\tfrac12(b^*)^3+(\tfrac12+s_0)b^*=b_0.
\]
The derivative changes sign between \(b_0\) and \(b_{\mathrm{cut}}\) when \(b_0>0\), and is zero at zero if \(b_0=0\). Its unique root gives the exact nearest value pair. An independent rational implementation encloses the optimum and checks 1,000 nearby boundary alternatives. [Prespecified scope and calculation](PROSPECTIVE_E700.md)

For Python replay, run the standard-library fixture with Python 3.11.

    python3.11 -B fixture_e700.py | cmp - generated.safe.json
