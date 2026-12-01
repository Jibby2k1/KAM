"""Count fit/dev capacity outside the prior SemEval source components."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from warnings import catch_warnings, filterwarnings
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array
from capacity import A, B, SCOUT_RELATIONS, check_witness, decode, form_components, pair_relation, sha, zip_read


def balanced_ip(groups):
    # Each component chooses at most one direction. The last row has n_A = n_B.
    keys = [(i, direction) for i,group in enumerate(groups) for direction in sorted(group)]
    count = len(keys)
    if not count:
        return 0
    row = np.array([i for i,_ in keys] + [len(groups)]*count)
    col = np.tile(np.arange(count), 2)
    a = np.array([1]*count + [1 if direction == A else -1 for _,direction in keys])
    limits = np.array([1]*len(groups) + [0])
    matrix = coo_array((a,(row,col)),shape=(len(limits),count)).tocsc()
    with catch_warnings():
        filterwarnings("ignore", message="Unrecognized options detected.*threads", category=RuntimeWarning)
        result = milp(-np.ones(count), integrality=np.ones(count), bounds=Bounds(0,1),
                      constraints=LinearConstraint(matrix,0,limits), options={"threads":1})
    assert result.success and result.mip_gap <= 1e-10
    x=np.rint(result.x).astype(np.int64)
    assert np.all(abs(x-result.x)<1e-8) and np.all((matrix@x)>=0) and np.all((matrix@x)<=limits)
    return int(x.sum())//2


def count(archive, parent, protocol, out):
    rows,_ = decode(zip_read(archive)[0])
    groups,_ = form_components(rows)
    pure={k:v for k,v in groups.items() if len({r.relation for r in v})==1}
    selected={f:pair_relation(pure,f)[1] for f in SCOUT_RELATIONS}
    parent_record=json.loads(parent.read_bytes())
    witness=check_witness(selected,rows,groups)
    assert witness == parent_record["private_selection_commitment_sha256"]
    test={x for p in selected.values() for pair in p for x in pair}
    test_component={k for k,v in pure.items() if test.intersection(r.id for r in v)}
    assert len(test) == len(test_component) == 96
    output={}
    for family in SCOUT_RELATIONS:
        eligible = [set(r.direction for r in v) for k,v in pure.items()
                    if k not in test_component and v[0].relation == family]
        supports = Counter(direction for group in eligible for direction in group)
        formula=min(supports[A],supports[B],len(eligible)//2)
        assert formula==balanced_ip(eligible)
        output[family]={"remaining_components":len(eligible),"supports_a":supports[A],"supports_b":supports[B],
                        "balanced_max_each_direction":formula,"passed":formula >= 28}
    payload={"protocol_sha256":sha(protocol.read_bytes()),"parent_receipt_sha256":sha(parent.read_bytes()),
             "parent_test_component_excluded":len(test_component),"training_model_stages_opened":False,
             "families":output,"joint_passed":all(c["passed"] for c in output.values())}
    with out.open("x") as stream:
        json.dump(payload,stream,sort_keys=True,indent=2)
        stream.write("\n")
    print(payload,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for p in ("archive","parent","protocol","out"):
        parser.add_argument(f"--{p}",type=Path,required=True)
    args=parser.parse_args()
    count(args.archive,args.parent,args.protocol,args.out)
