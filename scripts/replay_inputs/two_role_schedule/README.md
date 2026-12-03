# E683 replay

Use Python 3.11+ and the exact E677 stage. From this directory run:

    sh check.sh /absolute/path/to/rival_curvature_transfer python3.11

The checker supplies the exact parent digest embedded in the E683 fit worker, verifies source and result checksums, replays the exact example, re-enumerates fit-only schedules in a fresh directory, and verifies both deterministic outputs byte-for-byte. The held stage accepts the fit receipt only after the immutable digest matches. The original E677 held data and outcomes are not inputs.

[Result and scope](RESULT.md) · [Parent generated experiment](../rival_curvature_transfer/RESULT.md)

The seven formal statements check the weak and tight directional dual certificate, two-coordinate mix law, three-coordinate balance direction and exact sign examples. With Lean 4.23.0 and Mathlib v4.23.0 commit 37df177aaa770670452312393d4e84aaad56e7b6, point LEAN_PATH to the built Mathlib tree and its package dependencies, build TwoRoleSchedule.lean from formal into a separate output directory, and compare the output of AuditTwoRoleSchedule.lean to formal/lean-audit.txt. The compiler was run with warnings treated as errors.
