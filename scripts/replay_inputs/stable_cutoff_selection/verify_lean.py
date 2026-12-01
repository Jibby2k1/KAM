#!/usr/bin/env python3
"""Verify the standalone stable-cutoff proof and its axiom audit."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
PROOF = ROOT / "StableCutoffSelection.lean"
AUDIT = ROOT / "lean-audit.txt"
VERSION = "4.23.0"
LEAN_COMMIT = "50aaf682e9b74ab92880292a25c68baa1cc81c87"
MATHLIB_COMMIT = "37df177aaa770670452312393d4e84aaad56e7b6"
STANDARD = {"propext", "Classical.choice", "Quot.sound"}
THEOREMS = (
    "equal_scores_choose_earliest",
    "ordinal_prefix_precedes_remaining",
    "cutoff_membership_iff",
    "cutoff_card",
    "cutoff_precedes_outside",
    "stable_exact_selection_unique",
    "cutoff_eq_exact_top",
    "sorted_cutoff_eq_full_prefix",
)


def lines_for_proof():
    return [f"Lean {VERSION} {LEAN_COMMIT}", f"Mathlib {MATHLIB_COMMIT}",
            f"StableCutoffSelection.lean {sha256(PROOF.read_bytes()).hexdigest()}"]


def compile_audit(lake, lean, mathlib):
    version = subprocess.check_output([str(lean), "--version"], text=True)
    assert f"version {VERSION}," in version and f"commit {LEAN_COMMIT}," in version
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=mathlib, text=True).strip() == MATHLIB_COMMIT
    source = PROOF.read_text()
    commands = [f"#print axioms KAM.StableCutoffSelection.{name}" for name in THEOREMS]
    with TemporaryDirectory(prefix="kam-stable-cutoff-lean-") as work:
        path = Path(work) / PROOF.name
        path.write_text(source + "\n" + "\n".join(commands) + "\n")
        result = subprocess.check_output([str(lake), "env", str(lean), "-DwarningAsError=true", str(path)],
                                         cwd=mathlib, text=True)
    rows = re.findall(r"'KAM\.StableCutoffSelection\.(\w+)' depends on axioms: \[([^\[\]]*)\]", result)
    assert len(rows) == len(THEOREMS) and tuple(name for name,_ in rows) == THEOREMS
    result_lines = []
    for name, printed in rows:
        axioms = [word.strip() for word in printed.split(",") if word.strip()]
        assert set(axioms) <= STANDARD
        result_lines.append(f"{name}: {', '.join(axioms)}")
    return "\n".join([*lines_for_proof(), *result_lines]) + "\n"


def verify_archived(data):
    assert "sorryAx" not in data
    header, rows = data.splitlines()[:3], data.splitlines()[3:]
    assert header == lines_for_proof() and len(rows) == len(THEOREMS)
    for row, expected in zip(rows,THEOREMS,strict=True):
        name, axioms = row.split(": ",maxsplit=1)
        assert name == expected and set(axioms.split(", ")) <= STANDARD
    assert tuple(re.findall(r"^theorem (\w+)",PROOF.read_text(),re.M)) == THEOREMS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mathlib", type=Path)
    parser.add_argument("--lake", type=Path)
    parser.add_argument("--lean", type=Path)
    parser.add_argument("--record",action="store_true",help="print a fresh canonical audit")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires active assertions.")
    if any((args.mathlib,args.lake,args.lean)):
        if not all((args.mathlib,args.lake,args.lean)):
            parser.error("Supply --mathlib, --lake and --lean together.")
        fresh = compile_audit(args.lake.resolve(),args.lean.resolve(),args.mathlib.resolve())
        verify_archived(fresh)
        if args.record:
            print(fresh,end="")
        else:
            assert fresh == AUDIT.read_text()
            print("Recompiled eight theorems with warnings as errors and matched the archived axiom audit.")
    else:
        if args.record:
            parser.error("Audit recording requires Lean and Mathlib paths.")
        verify_archived(AUDIT.read_text())
        print("Verified the exact source fingerprint and eight archived Lean axiom rows.")
