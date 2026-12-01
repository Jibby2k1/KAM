# Bookworm tag extension

The generated replay opens the old bounded codec and current delete adapter. The extension gives Bookworm tag 3 in the existing codename byte, leaving tags 1 and 2 and the zero vacancy value fixed. An observation's operation tag and its codename tag occupy distinct positions in the wire frame. All arms retain the same fixed row width and 131-slot allocation.

From the repository root, run the generated check with a new output path.

```bash
PYTHONPATH=scripts/replay_inputs/debian_revision_bounded_codec:scripts/replay_inputs/debian_revision_delete_v2 \
  python3.11 -B scripts/replay_inputs/debian_revision_bookworm/check.py "$NEW_RECEIPT"
```

The saved check covers byte-exact old frames, old snapshot restoration, an independent same-name Bookworm Put and Delete, and atomic rejection of unassigned tags. The archived signed Release preflight establishes source metadata separately. [Lean tag proof](../../../docs/research/BookwormTagExtension.lean) · [Generated receipt](../../../results/general_benchmarks_evidence_loss/ld-debian-bookworm-codec-smoke.json)
