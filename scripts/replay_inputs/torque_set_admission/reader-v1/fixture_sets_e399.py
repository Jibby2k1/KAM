"""Check complete representability and rejection on the compiled grammar."""
from itertools import combinations
from sets_e399 import CAP, IDS, State, path_for

cases=[(),(1,),(256,),tuple(range(1,33)),tuple(range(225,257))]
cases.extend(combinations(range(1,17),3))
cases.extend(combinations((1,9,10,19,99,100,199,200,250,255,256),2))
for choices in cases:
    state=State(IDS)
    path=path_for(choices)
    assert len(path)<=65
    for decision in path:
        assert decision in state.legal()
        state.append(decision)
    assert state.positions==choices and state.phase=="done" and not state.legal()
state=State(2)
assert state.choice([0.]*260)==0
state.append(1)
assert state.choice([0.]*260)==4
state.append(4)
assert state.choice([0.]*260)==2
state.append(3)
try:
    state.append(4)
except ValueError:
    pass
else:
    raise AssertionError("duplicate was considered legal")
assert state.legal()==range(5,6)
print(f"E399 deterministic set grammar passed {len(cases)} generated sets; maximum output has {CAP} IDs.")
