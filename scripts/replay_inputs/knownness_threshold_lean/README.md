# Knownness threshold feasibility and shared coverage

At a nonnegative threshold $t$, the fixed reader accepts a uniquely ranked top candidate only when its confidence is strictly above $t$. Among known/absent pairs, a known view must rank the correct address uniquely. The absent view may tie immediately. Otherwise its top confidence is $a$, and abstention requires $t\ge a$. For a tied absent top take $a=0$. Let $b$ denote the known confidence.

The exact joint-success interval is $[\max(0,a),b)$ when the known ranking is correct. An incorrect known ranking gives an empty success set. The left endpoint is accepted as a cutoff because equality abstains on the absent view. The right endpoint fails because equality abstains on the known view. The proof checks the exclusive rank-failure, nonpositive-known, confidence-conflict, and feasible categories.

To search for maximum shared coverage, take any nonnegative $t$. If some pairs succeed, choose the greatest left endpoint among those pairs. This endpoint is at most $t$, so it stays strictly below every already covered right endpoint. It therefore covers a superset of the original successes. If no pairs succeed, zero suffices. Selecting the highest count over this finite set yields a global maximum. Repeated or coincident endpoints require no distinctness assumption.

The sharp two-pair example is $[0,1)$ and $[1,2)$. Both pairs can succeed at their own thresholds, and the best shared threshold succeeds on exactly one. The two half-open intervals meet at the equality boundary without overlapping.

[Lean source](KnownnessThresholdSweep.lean) and its [axiom audit](axiom-audit.txt) cover 26 declarations. The independent exact-rational fixture covers 392 scalar pair profiles and 1,820 generated panels up to size four. It checks 14,218 leftward coverage moves. The proof uses fixed real scores and an already defined correctness relation. A best shared threshold computed on held pairs remains a label-informed ceiling.

The earlier first-token theorem in this repository models an alternate-decoding policy. E056 concerns only the strict unique-top confidence rule and maximum coverage from its feasible left endpoints. The locked E237 source-protocol digest is recorded in [verification metadata](verification.json).

Run the shell verifier with Python 3, Lean 4.23.0 and an installed Mathlib v4.23.0 checkout at commit 37df177aaa770670452312393d4e84aaad56e7b6. Set MATHLIB_DIR to that checkout. If Lean and Lake are outside PATH, set LEAN_EXE and LAKE_EXE. The verifier compiles in temporary storage and checks the exact axiom and generated fixture receipts.
