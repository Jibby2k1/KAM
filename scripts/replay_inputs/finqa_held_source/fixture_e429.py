"""Generated exposure graph and unchanged carrier checks."""
from admit_finqa_test import graph, scope
from admit_finqa_dev import make_items, encode

def V(role, identity, group, inventory, question):
    return role, (identity, group, inventory, question)

v=[
    V("fit","f","fit-report","fp","fq"),
    V("tuning","u","tune-report","up","uq"),
    V("excluded-dev-overlap","x","never-fit","xp","xq"),
    V("dev","d","seen-dev","dp","dq"),
    V("test","t0","fit-report","p0","q0"),
    V("test","t1","novel-report","p1","q0"),
    V("test","t2","test-other","p2","yq"),
    V("test","t3","never-fit","p3","zq"),
    V("test","t4","other","p4","dq"),
    V("test","t5","unseen","p5","uq"),
]
r=graph(v)
assert r[0]==r[4]==r[5] and r[1]==r[9] and r[3]==r[8]
_,selected,strict,n=scope(v)
assert selected==[2,3] and strict==[2]
assert n["official_test_questions"]==6 and n["primary_unseen_questions"]==2
assert n["direct_test_row_overlap_by_key"]=={"id":0,"report":1,"inventory":0,"question":2}
only_via_unfitted = v[:3] + [V("excluded-dev-overlap","e","fit-report","overlap-bridge","e0"),
                            V("test","t","test-unshared","overlap-bridge","t0")]
assert scope(only_via_unfitted)[1:3] == ([0], [])
native={"id":"ACME/2020/page_2.pdf-0","pre_text":["A sentence"],"post_text":["Another sentence"],
        "table":[["","2020"],["Value","2"]],"qa":{"question":"What was the value?","gold_inds":{"table_1":"v"}}}
a=make_items(encode([native]),1)[1][0].carrier
native["qa"]["gold_inds"]={"text_0":"other"}
b=make_items(encode([native]),1)[1][0].carrier
assert a==b
print('{"generated_only":true,"transitive_test_only_bridge":true,"untouched_earlier_roles":true,"blind_annotation_mutation_parity":true}')
