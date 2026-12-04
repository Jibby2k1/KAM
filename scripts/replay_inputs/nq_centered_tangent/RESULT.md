# Centered BF16 edits match distance more often than direction

The centered design makes the four ideal displacements match size and radial component by construction. After the native BF16 add, 20 of the 52 Natural Questions development articles keep matched size and radial component in all 12 states. **Zero articles preserve the intended directions and centered midpoints**, below the 24-article gate. No language-model forward pass or answer score was part of this check. [Registered rules](PROTOCOL.md) · [Exact aggregate](feasibility.safe.json)

![Two independent donor directions can move the same distance from the intact state at different angles. Centered signed edits start from the same state and lie in its tangent plane.](../../../docs/demo/media/nq-centered-tangent.png)

[Vector figure](../../../docs/demo/media/nq-centered-tangent.pdf) · [Schematic reproduction](plot_centered_tangent.py)

## What survives the native arithmetic?

| Cumulative requirement across all 12 states | Articles |
| --- | ---: |
| Source-qualified and both tangent directions resolved | 52 |
| All four signs can bracket the common dose under the cap | 35 |
| Achieved edits also have matched norms | 23 |
| Achieved edits also meet the radial conditions | 20 |
| Each edit also points along its intended signed direction | **0** |
| Complete match across direction, midpoint and all other checks | **0** |

All 594 checkpoint cells with a sufficient cap bracketed the dose and gave four outputs distinct from one another and the intact output. Of these cells, 25 failed the norm match and 20 failed the radial match. In every evaluated cell at least one direction missed the 0.95 cosine threshold and at least one plus/minus pair missed the 0.10-dose midpoint tolerance. The mean of the worst directional cosine across the four signs was **0.419**, and even the best cell's worst cosine was **0.627**. The mean of the larger two midpoint errors was **0.681×** the target dose. These are state-level diagnostics, separate from the article-wide gate.

The ideal geometry and the achieved edits ask different questions. At the typical dose of about **0.011 residual units** (mean across the 52 articles), length matching can succeed while rounding redirects the edit. This design stops without scoring answers, just as the independent two-ray design stopped under its own requirements. Neither feasibility test estimates how the evidence direction affects answers. [Original donor gate](../nq_upstream_development/RESULT.md)

## Exact geometry and its limits

For an intact outgoing row $r$ and donor difference $u$, remove the component parallel to $r$ before normalization. A unit direction $v$ in the remaining plane gives $\langle r,\pm dv\rangle=0$, $\|\pm dv\|=d$ for $d\ge0$, and $\|r\pm dv\|^2=\|r\|^2+d^2$. An orthogonal unit sham $z$ in the same plane gives the same three identities. The evidence direction disappears if $u$ is parallel to $r$. For an endpoint error $e$, the change in the dose is at most $\|e\|$, and the radial inner product can change by at most $\|r\|\|e\|$. [Centered tangent proof](formal/CenteredTangent.lean) · [Compiler and axiom audit](formal/centered-tangent-lean-audit.txt)

A monotone coordinate cast and add map gives monotone displacement norm along each ray. This justifies bracketing under that assumption. It does not make every intermediate dose representable. Lean includes a monotone step that reaches dose one and skips one half. The physical audit checks the actual stored words separately. [Dose order and nonattainment proof](formal/RepresentedDose.lean) · [Axiom audit](formal/represented-dose-axioms.txt)

HPG CPU job `54137558` completed under UF-DSI in 24 seconds. The authenticated aggregate SHA-256 is `d96b0570333127e14dcfea06b0888c5f6283f8be008c2b83eb0855c66a8d164b`. The worker checked all 624 article-state cells against the previously frozen stock capture provenance. It accessed no saved score values, performed no model forward, and issued no continuation plan. [Batch](feasibility.sbatch) · [Owner geometry check](feasibility.py) · [Invented fixture](fixture_feasibility.py)
