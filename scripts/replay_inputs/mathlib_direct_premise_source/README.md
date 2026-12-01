# Mathlib direct-premise source preflight

This audit tests whether a small theorem-statement retrieval corpus can use exact direct references from checked Lean proof terms. It uses the local Lean 4.23.0 and Mathlib 4.23.0 caches. The protocol pins the Mathlib commit, Apache-2.0 license, three source files and their compiler artifacts. The three modules are reserved for source qualification. A separate model study would need fresh, dependency-aware roles.

The probe compares an earlier theorem directly referenced in a target's compiled proof with three earlier theorem statements absent from the target's proof and type. Every candidate must come from the same source module and namespace as the target. Lean's source metadata and the pinned source identifier verify declaration ordering. The exact extraction excludes a theorem name if it also occurs directly in the target statement. Controls match the witness's syntactic conclusion head, differ by at most one leading binder, and fall within the fixed statement-node-size ratio. These are statement complexity proxies. The labels identify direct use in one checked proof and leave transitive references and alternative proofs possible. Candidate text and target statements remain sealed for any future independently designed corpus build.

Two independent expression scans agreed for 196 cached public theorem rows. The source-order check retained 183 named declarations. None of the retained theorems depended on `sorryAx`. The generated canary exercises a direct witness, the exclusion for a theorem named in the target statement and an absent reference. The cached extraction took 6.63 seconds on one local process.

| Namespace family | Ordered named theorems | Targets with earlier direct witness | Targets with three matched controls | Greedy banks with disjoint declaration roles |
| --- | ---: | ---: | ---: | ---: |
| List rotations | 94 | 80 | 56 | 9 |
| Binomial coefficients | 54 | 42 | 30 | 7 |
| Finite-set powersets | 35 | 17 | 11 | 2 |

A bank uses five distinct declarations, one target, one witness and three controls. The frozen procedure required eight eligible targets and three greedy banks in each family. Powersets missed the greedy-bank condition. A separately labeled exact packing diagnostic checked 59 target/role sets over 1,393 memoized states, and found a maximum of **three** powerset banks under the same source roles and compatibility criteria. This preserves the registered negative and identifies the greedy selection as the limiting factor in that family.

The home declaration sets are pairwise disjoint. The powerset proofs directly reference one home binomial theorem, and the pairs of families share 12, 22 and 24 exact direct proof references. These dependencies preclude treating the theorem rows as independent corpus replications. No KAM proofs, model scores, external dev/test files, statement text or direct-label rows are included.

## Verify and replay

Run `python3 -B verify_public.py` here for the public commitments and aggregate decisions. The pinned Lean and Mathlib caches can rederive the references privately. Use Lean and Lake from the same 4.23.0 toolchain, Python 3.10 or newer, and the exact cache artifact pins in `protocol.json`. From this directory, assign this path as the package root, then run Lean from the Mathlib root.

```sh
package="$(pwd)"
mathlib=/path/to/pinned/mathlib
work=/path/to/private/replay
mkdir -m 700 "$work"
(cd "$mathlib" && lake env lean "$package/Extract.lean") > "$work/exact-private.jsonl"
python3 -B "$package/summarize.py" --repo "$mathlib" --projection "$work/exact-private.jsonl" --seconds 6.63 --out "$work/aggregate.json"
python3 -B "$package/audit_powersets_packing.py" --repo "$mathlib" --projection "$work/exact-private.jsonl" --result "$work/aggregate.json" --out "$work/exact-packing.json"
```

The `--seconds` argument records the historical extraction time in a replay of the archived aggregate. Measure and substitute the local elapsed seconds when comparing new captures. The exact packing receipt has a separate local solver-time field. Keep the private reference projection out of the repository.
