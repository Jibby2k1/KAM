# Finite connectivity of two checkpoint trajectories

Normalize each nonzero learned write map by its Frobenius norm. Regard each saved checkpoint on each route as a vertex. For distance \(d\), a graph edge exists when \(d(x,y)\le r\). Vertices on different routes stay distinct even if their maps coincide. Within either route, the first connected threshold is the largest edge length in a minimum spanning tree of that route's finite complete distance graph. The figure code computes this with Prim's algorithm. [Planned measurements](../PROTOCOL.md)

Write \(a,b\) for the two within-route connectivity thresholds and \(c\) for the first cross-route edge length. The graph has two connected components with one entire route in each exactly when \(\max(a,b)\le r<c\). The upper end is open because the exact first cross edge merges the components. If \(c\le\max(a,b)\), the interval is empty. The Lean statement uses reachability by a finite chain, the two threshold specifications and an attained cross minimum. It proves the statement independently of a particular implementation of Prim's algorithm.

The gap has an error bound. If every pairwise distance changes by at most \(\epsilon\), any within-route path at \(r\) survives at \(r+\epsilon\). The two within-route thresholds and the minimum cross-edge length therefore each change by at most \(\epsilon\). The signed gap \(c-\max(a,b)\) moves by at most \(2\epsilon\). In a normed space, moving every normalized point by at most \(\delta\) bounds pairwise distance changes by \(2\delta\) by the triangle inequality. Thus a measured gap larger than \(4\delta\) has a positive stability cushion for those changes to the same vertices. Measuring a population, changing which snapshots are retained or normalizing a nearly zero map is a separate problem.

Lean 4.23.0 with Mathlib v4.23.0 checks five statements with warnings treated as errors. The recorded axioms are propositional extensionality, classical choice and quotient soundness.

    sh check.sh /path/to/mathlib /path/to/lean
