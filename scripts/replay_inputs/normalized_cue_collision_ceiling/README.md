# A ceiling for selectors that see only a normalized cue

On a finite assessment panel, suppose each case has a distinct associated target identity. A deterministic selector may return one identity or abstain, using only its observable cue. Correct cases must have distinct cues. If two correct cases shared a cue, the selector would emit the same identity for both, which contradicts target uniqueness. Thus the maximum correct count is at most the number of distinct cues. For a nonempty panel the corresponding accuracy ceiling is the distinct-cue count divided by panel size.

The upper bound applies separately at fixed cutoffs and to success at both cutoffs. Each cutoff may have its own selector and fixed candidate bank. A case-specific observation that changes the candidate bank, provides additional text, or carries state about earlier cases is part of the effective cue. Include those observations when defining collisions. The identity assumption applies within the assessed panel, and the theorems concern exact associated identities.

An unrestricted panel-aware oracle attains the singleton ceiling by choosing one panel case per cue and returning its target. This existence proof uses assessed labels. Any operational candidate constraint can lower its attainable count. For a list with capacity \(k_x\) on cue \(x\), Lean also verifies the sharp count

\[
\sum_x \min\bigl(k_x,\,|\{i : \operatorname{cue}(i)=x\}|\bigr),
\]

where the sum runs over observed cues. A uniform capacity \(k\) gives the simpler upper bound of \(k\) times the number of distinct cues. This list statement scores inclusion anywhere in the list. [Lean source](CueCollisionCeiling.lean)

This package concerns a finite observation map. The normalization algorithm, validity of the source association, generalization to new panels and ambiguity of the underlying language require separate evidence. The construction follows the distinction between observable-input collisions and exact decoding on shared fibers. [Paired evidence collisions](../../../docs/research/EvidenceCollision.lean), [exact readout on observation fibers](../../../docs/research/RevisionReadoutScaling.lean)

## Verify

Six public theorems compiled under Lean 4.23.0 with warnings treated as errors. The axiom audit contains only `propext`, `Classical.choice` and `Quot.sound`. [Axiom audit](lean-audit.txt)

```sh
proof=scripts/replay_inputs/normalized_cue_collision_ceiling/verify_lean.py
python3.11 -B "$proof"
python3.11 -B "$proof" --mathlib "$mathlib" --lake "$lake" --lean "$lean"
```

The first command checks the exact source fingerprint and archived theorem rows. The second recompiles the source with the pinned Mathlib checkout and compares the new audit to the archived result. Set `lake` and `lean` to the executables from the same pinned Lean release.
