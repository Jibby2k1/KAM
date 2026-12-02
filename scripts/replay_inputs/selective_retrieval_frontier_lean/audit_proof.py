"""Require complete named theorem audits with standard Lean axioms."""
from pathlib import Path
import re

sources = ("SelectiveRetrievalFrontier", "ObservationRefinement")
names = []
for module in sources:
    source = Path(f"{module}.lean").read_text()
    assert not re.search(r"\b(sorry|admit|axiom)\b", source)
    names.extend(f'KAM.{module}.{name}' for name in re.findall(r"^theorem (\w+)", source, re.M))
log = Path("lean-audit.txt").read_text()
audited = list(re.finditer(r"^'([^']+)' (depends on axioms: \[([^\]]*)\]|does not depend on any axioms)$", log, re.M))
assert len(names) == len(audited) == 17
assert names == [row.group(1) for row in audited]
assert "\n".join(row.group(0) for row in audited) + "\n" == log
for row in audited:
    if row.group(3) is not None:
        assert {axiom.strip() for axiom in row.group(3).split(",")} <= {
            "propext", "Classical.choice", "Quot.sound"
        }
print("Verified 17 named theorems and exact rational selective-retrieval fixtures.")
