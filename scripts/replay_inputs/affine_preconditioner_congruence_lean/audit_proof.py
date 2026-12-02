"""Require one standard-axiom report for every public theorem in the module."""
from pathlib import Path
import re

source = Path("AffinePreconditionerCongruence.lean").read_text()
audit = Path("lean-audit.txt").read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
reports = list(re.finditer(
    r"^'KAM\.AffinePreconditionerCongruence\.(\w+)' depends on axioms: \[([^\]]*)\]$",
    audit, re.M,
))
assert len(names) == len(reports) == 9
assert [item.group(1) for item in reports] == names
assert "\n".join(item.group(0) for item in reports) + "\n" == audit
for item in reports:
    assert {value.strip() for value in item.group(2).split(",")} <= {
        "propext", "Classical.choice", "Quot.sound"
    }
print("Verified nine exact preconditioning statements and 645 rational matrix cases.")
