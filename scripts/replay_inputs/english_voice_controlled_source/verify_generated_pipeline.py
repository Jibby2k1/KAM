"""End-to-end generated positive and wrong-surface controls for the zero-count source audit."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from audit_controlled import census, diagnose, pinned, protocol, supplement_xpos

ACTIVE = """# sent_id = generated-active
1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_
2\ttechnician\ttechnician\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_
3\trepaired\trepair\tVERB\tVBD\tTense=Past|VerbForm=Fin\t0\troot\t_\t_
4\tthe\tthe\tDET\tDT\t_\t5\tdet\t_\t_
5\tvalve\tvalve\tNOUN\tNN\tNumber=Sing\t3\tobj\t_\t_
6\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_
""".encode()
PASSIVE = """# sent_id = generated-passive
1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_
2\tcart\tcart\tNOUN\tNN\tNumber=Sing\t4\tnsubj:pass\t_\t_
3\twas\tbe\tAUX\tVBD\tTense=Past|VerbForm=Fin\t4\taux:pass\t_\t_
4\trepaired\trepair\tVERB\tVBN\tTense=Past|VerbForm=Part\t0\troot\t_\t_
5\tby\tby\tADP\tIN\t_\t6\tcase\t_\t_
6\tstaff\tstaff\tNOUN\tNN\tNumber=Sing\t4\tobl:agent\t_\t_
7\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_
""".encode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-code", type=Path, required=True)
    ns = parser.parse_args()
    folder = ns.native_code.resolve()
    spec = protocol()
    prior = spec["native_result"]
    pinned(folder / "audit.py", prior["audit_sha256"])
    pinned(folder / "fetch_pinned_train.py", prior["fetch_sha256"])
    config = json.loads(pinned(folder / "protocol.json", prior["protocol_sha256"]))
    sys.path.insert(0, str(folder))
    import audit
    if Path(audit.__file__).parent != folder:
        raise ValueError("native audit code path changed")
    docs = {}
    for role, data in (("active", ACTIVE), ("passive", PASSIVE)):
        docs[role] = ("news", audit.read_file(data, "fixture")[0], supplement_xpos(data))
    actives, anchors, _ = census(audit, config, spec, docs, set())
    assert len(actives) == len(anchors) == 1
    match = diagnose(audit, actives, anchors)
    assert match["maximum"]["pairs"] == 1 and match["minimum_gate"]["solver_status"] == "infeasible"
    assert diagnose(audit, actives, [replace(anchors[0], form="mended")])["max_pairs"] == 0
    assert diagnose(audit, actives, [replace(anchors[0], document=actives[0].document)])["max_pairs"] == 0
    assert census(audit, config, spec, docs, {"active"})[0] == []
    print("Generated complete positive, wrong inflection, and document role overlap checks passed")


if __name__ == "__main__":
    main()
