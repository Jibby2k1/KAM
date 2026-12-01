# Paired role and candidate-order invariance

The FewRel design presents two distinct mention identities. Its four views cross subject versus object with natural versus swapped candidate layout. The author annotation supplies the typed role for the two endpoints. Complementing the request asks for the other endpoint of that same relation instance. [Source protocol](../fewrel_role_source/README.md)

Let \(d=s_1-s_0\) be the raw gap between scores in positions 1 and 0, and let \(g\) be the gold position. The signed margin is the correct score minus the other score, or \((2g-1)d\). Swapping the identities transposes their identity-aligned scores and flips the gold position, preserving that margin. A role-complementary reader negates the raw gap when it complements the gold position, which also preserves the margin. Common score offsets may vary across views.

If a reader enforces both score transformations, its four strict decisions reduce to one canonical subject-orientation check per sentence. This equivariance is a hypothesis on the reader. The proof includes an example of unchanged slot scores yielding a margin reversal when the gold slot flips. [Lean source](FewRelPairedRoleInvariance.lean)

For the static control, suppose both sources have identical declared relation, role and position features in the canonical view and opposite required earlier/later directions. A deterministic policy produces the same raw gap on that shared input, and the two correctness conditions require opposite strict signs. That prevents a correct source pair in the canonical view and therefore prevents strict success on all eight views. The panel count is zero when every pair satisfies this feature-equality premise. Lexical, morphological or other features need their own equality checks if they enter the policy. [Existing general collision proof](../local_orientation_binding/README.md)

The earlier option-rotation proof addresses pooling to cancel additive slot bias. The present proof concerns per-view binary gap equivariance and a matched static-input obstruction. [Option rotation](../../../docs/research/ChoiceRotation.lean)

## Verification

Lean 4.23.0 independently compiled both pinned modules with warnings treated as errors. The thirteen-theorem audit uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/fewrel_paired_role_invariance/check.sh "$mathlib" "$lean" "$lake"
```
