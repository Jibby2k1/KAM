#!/usr/bin/env python3
"""Verify the exact source and independently rebuild the fixed-read Lean axiom audit."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
PROOF = HERE / "OrthogonalFixedReads.lean"
AUDIT = HERE / "lean-audit.txt"
BASE_SHA = "30f551f8a171811674d0848419b1c913c9d460bbf5f0f641103b2ce502692fc8"
VERSION = "4.23.0"
LEAN_COMMIT = "50aaf682e9b74ab92880292a25c68baa1cc81c87"
MATHLIB_COMMIT = "37df177aaa770670452312393d4e84aaad56e7b6"
SCOPE = "KAM.OrthogonalFixedReads"
STANDARD = {"propext", "Classical.choice", "Quot.sound"}
THEOREMS = (
    "cross_residual_after_step",
    "orthogonal_residual_unchanged",
    "residual_unchanged_iff_orthogonal",
    "orthogonal_gradient_steps_commute",
    "disjoint_coordinates_orthogonal",
    "scheduled_residual_by_count",
    "scheduled_residual_order_independent",
    "exposure_count_monotone",
    "unbounded_exposure_tends_to_infinity",
    "scheduled_residual_tends_to_zero",
    "scheduled_path_sum",
    "scheduled_path_order_independent",
    "scheduled_path_tends_to_joint_limit",
    "joint_limit_satisfies_reads",
    "orthogonalized_old_inner_zero",
    "orthogonalized_new_inner",
    "orthogonalized_norm_sq",
    "projected_step_residuals",
)


def headers(base):
    observed = sha256(base.read_bytes()).hexdigest()
    assert observed == BASE_SHA
    return [
        f"Lean {VERSION} {LEAN_COMMIT}",
        f"Mathlib {MATHLIB_COMMIT}",
        f"FixedReadLeastSquares.lean {observed}",
        f"OrthogonalFixedReads.lean {sha256(PROOF.read_bytes()).hexdigest()}",
    ]


def archived(base, text):
    rows = text.splitlines()
    assert rows[:4] == headers(base) and len(rows) == 4 + len(THEOREMS)
    assert tuple(re.findall(r"^theorem (\w+)", PROOF.read_text(encoding="utf-8"), re.M)) == THEOREMS
    for expected, row in zip(THEOREMS, rows[4:]):
        name, separator, raw = row.partition(": ")
        assert separator and name == expected
        assert set(raw.split(", ") if raw else ()) <= STANDARD


def rebuild(base, lean, lake, mathlib):
    version = subprocess.check_output([str(lean), "--version"], text=True)
    assert f"version {VERSION}," in version and f"commit {LEAN_COMMIT}," in version
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=mathlib, text=True).strip() == MATHLIB_COMMIT
    rows = headers(base)
    with TemporaryDirectory(prefix="kam-orthogonal-fixed-reads-") as directory:
        work = Path(directory)
        base_copy = work / "FixedReadLeastSquares.lean"
        base_copy.write_bytes(base.read_bytes())
        audit_copy = work / PROOF.name
        code = PROOF.read_text(encoding="utf-8")
        queries = "\n".join(f"#print axioms {SCOPE}.{name}" for name in THEOREMS)
        audit_copy.write_text(f"{code}\n{queries}\n", encoding="utf-8")
        env = {**os.environ, "LEAN_PATH": str(work)}
        cmd = [str(lake), "env", str(lean), "-DwarningAsError=true", f"--root={work}"]
        subprocess.run([*cmd, "-o", str(work / "FixedReadLeastSquares.olean"), str(base_copy)],
                       cwd=mathlib, env=env, check=True)
        output = subprocess.check_output([*cmd, str(audit_copy)], cwd=mathlib, env=env, text=True)

    axiom_re = re.compile(
        rf"'{re.escape(SCOPE)}\.(\w+)' (?:depends on axioms: \[([^\[\]]*)\]|does not depend on any axioms)"
    )
    matches = list(axiom_re.finditer(output))
    assert not axiom_re.sub("", output).strip() and len(matches) == len(THEOREMS)
    for name, match in zip(THEOREMS, matches):
        assert match[1] == name
        axioms = [entry.strip() for entry in (match[2] or "").split(",") if entry.strip()]
        rows.append(f"{name}: {', '.join(axioms)}")
    result = "\n".join(rows) + "\n"
    archived(base, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=HERE.parent / "fixed_read_least_squares/FixedReadLeastSquares.lean")
    for tool in ("lean", "lake", "mathlib"):
        parser.add_argument("--" + tool, type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be active.")
    tool_paths = (args.lean, args.lake, args.mathlib)
    if any(tool_paths) or args.record:
        if not all(tool_paths):
            parser.error("Supply --lean, --lake and --mathlib together to recompile.")
        fresh = rebuild(args.base, *(item.resolve() for item in tool_paths))
        if args.record:
            print(fresh, end="")
        else:
            assert fresh == AUDIT.read_text(encoding="utf-8")
            print(f"Recompiled both source modules, audited {len(THEOREMS)} public theorems, and matched the archive.")
    else:
        archived(args.base, AUDIT.read_text(encoding="utf-8"))
        print(f"Verified the source fingerprints and {len(THEOREMS)} archived axiom rows.")
