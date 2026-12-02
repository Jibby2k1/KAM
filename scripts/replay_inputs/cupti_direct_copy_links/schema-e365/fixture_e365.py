"""Generated positive and independent copy-structure mutations."""
from copy import deepcopy
from pathlib import Path
import sys

from copy_schema_e365 import classify
from verify_e358 import bounded, inherited


FIXTURE="45f36250ecae3269c0e60e8dbd064d64d9415d45f568593fb969859a372e9758"


def check(stage):
    original=inherited(stage)
    sys.modules["verify_e342"]=original
    namespace={}
    exec(compile(bounded(stage/"fixture_e342.py",32768,FIXTURE),"fixture_e342.py","exec"),namespace)
    _, rows=namespace["wires"]()
    encode=namespace["encode"]
    traced=lambda wire: original.decode(encode(wire),True)
    base=classify(original,traced(rows))
    assert base["strict_first_failure"] is None
    assert base["staging_operations_with_single_link"]==16
    first=next(i for i,row in enumerate(rows) if row[0]=="copy" and row[-1]=="d2d")
    cases=[
        (8,0,"copy-structure","copy_count_zero"),
        (2,2**32-1,"copy-runtime-link","runtime_correlation_all_ones_u32"),
        (7,1,"copy-structure","linked_bytes_mismatch"),
        (5,0,"copy-structure","timestamps_not_strict_positive"),
        (3,1,"copy-structure","nonzero_graph_or_node_on_staging_copy"),
    ]
    for field,value,reason,census in cases:
        copy=deepcopy(rows)
        copy[first][field]=value
        result=classify(original,traced(copy))
        assert result["strict_first_failure"]==reason and result["field_check_counts"][census]==1, (reason,result)
    print("Exact 16-copy generated fixture and five independent field diagnoses passed.")


if __name__=="__main__":
    check(Path(sys.argv[1]))
