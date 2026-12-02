"""Exact 513-token window audit. Output contains no positions or token IDs."""
from collections import Counter, defaultdict

import numpy as np

WIDTH=513
VOCAB_LIMIT=1<<17
CHUNK=262_144


def first_key(first,second,third):
    f=np.asarray(first,dtype=np.uint64)
    s=np.asarray(second,dtype=np.uint64)
    t=np.asarray(third,dtype=np.uint64)
    return f | (s<<17) | (t<<34)


class Verifier:
    def __init__(self,banks):
        self.lookup=defaultdict(list)
        for role,rows in banks.items():
            if rows.ndim!=2 or rows.shape[1]!=WIDTH or np.max(rows)>=VOCAB_LIMIT:
                raise ValueError("Unexpected prospective token geometry")
            keys=first_key(*rows[:,:3].T)
            for k,row in zip(keys,rows,strict=True):
                self.lookup[int(k)].append((role,row))
        self.sorted_keys=np.asarray(sorted(self.lookup),dtype=np.uint64)
        if not len(self.sorted_keys):
            raise ValueError("Empty prospective exact windows")
        self.scope=Counter()

    def verify_sequence(self,tape,role,scope=None):
        if len(tape)<WIDTH:
            return Counter()
        if tape.ndim!=1 or np.max(tape)>=VOCAB_LIMIT:
            raise ValueError("Bad checked historical token geometry")
        matches=Counter()
        for offset in range(0,len(tape)-WIDTH+1,CHUNK):
            stop=min(offset+CHUNK,len(tape)-WIDTH+1)
            key=first_key(tape[offset:stop],tape[offset+1:stop+1],tape[offset+2:stop+2])
            probe=np.searchsorted(self.sorted_keys,key)
            safe=np.minimum(probe,len(self.sorted_keys)-1)
            exact_prefix_positions=np.flatnonzero((probe<len(self.sorted_keys)) & (self.sorted_keys[safe]==key))
            for x in exact_prefix_positions:
                actual=tape[offset+x:offset+x+WIDTH]
                for candidate_role,expected in self.lookup[int(key[x])]:
                    if np.array_equal(expected,actual):
                        matches[f"{candidate_role}×{role}"]+=1
        self.scope[role]+=len(tape)-WIDTH+1 if scope is None else scope
        return matches


def fixture():
    zero=np.arange(513,dtype="<u4")
    near=zero.copy()
    near[-1]+=1
    exact=np.concatenate([np.arange(77,dtype="<u4")+4000,zero,np.arange(63,dtype="<u4")+2000])
    a=Verifier({"candidate":np.array([zero])})
    assert a.verify_sequence(near,"past")=={}
    assert a.verify_sequence(exact,"past")=={"candidate×past":1}
    assert a.verify_sequence(zero[:-1],"too_short")=={}
    return True
