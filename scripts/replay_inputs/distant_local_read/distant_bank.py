"""Exact suffix continuations within and beyond a fixed local input."""
import numpy as np

LOCAL=128
LONG=512
HISTORY=2048
WIDTH=24
MIN_AGE=8
DEPTH=4


class PrefixIndex:
    def __init__(self, tokens):
        assert len(tokens)>DEPTH and np.max(tokens)<65536 and np.min(tokens)>=0
        local=tokens.astype(np.uint64)
        keys=local[:-1]
        self.index={}
        for depth in range(1,DEPTH+1):
            if depth>1:
                keys=(keys[:-1]<<np.uint64(16))|local[depth-1:-1]
            positions=np.arange(depth,len(local),dtype=np.int32)
            order=np.argsort(keys,kind="stable")
            self.index[depth]=(keys,keys[order],positions[order])

    def rank(self, t, region, widths=WIDTH):
        found={}
        for depth in range(DEPTH,0,-1):
            keys,sorted_keys,ends=self.index[depth]
            key=keys[t-depth]
            l,r=np.searchsorted(sorted_keys,key,side="left"),np.searchsorted(sorted_keys,key,side="right")
            choices=ends[l:r]
            lower=max(depth,t-HISTORY)
            upper=t-MIN_AGE
            if region=="local":
                lower=t-LOCAL+depth
            elif region=="far":
                upper=t-LOCAL-1
            elif region=="outside512":
                upper=t-LONG-1
            lo,hi=np.searchsorted(choices,lower),np.searchsorted(choices,upper,side="right")
            for pos in choices[lo:hi][::-1]:
                if pos not in found:
                    found[int(pos)]=depth
                if len(found)==widths:
                    break
            if len(found)==widths:
                break
        return list(found.items())


def sham_id(tokens, classes, t, pos):
    original=tokens[pos]
    limit=t-LOCAL-1
    floor=max(0,t-HISTORY)
    for distance in range(1,9):
        for neighbor in (pos-distance,pos+distance):
            if floor<=neighbor<=limit:
                value=tokens[neighbor]
                if classes[value]==classes[original] and value!=original:
                    return int(value)
    return int(original)


def make_bank(tokens, positions, classes):
    index=PrefixIndex(tokens)
    out={}
    for region, width in (("local",24),("full",24),("far",6),("outside512",24)):
        data=np.zeros((len(positions),width,4),np.uint16)
        for j,raw_t in enumerate(positions):
            t=int(raw_t)
            for k,(r,d) in enumerate(index.rank(t,region,width)):
                v=int(tokens[r])
                swap=sham_id(tokens,classes,t,r) if r<t-LOCAL else v
                data[j,k]=v,t-r,d,swap
        out[region]=data
    return out


def brute(tokens,t,region,width):
    prior=[]
    for s in range(max(0,t-HISTORY),t-MIN_AGE+1):
        if (region=="far" and s>=t-LOCAL) or (region=="outside512" and s>=t-LONG):
            continue
        floor=t-LOCAL if region=="local" else 0
        max_d=min(DEPTH,s-floor)
        hits=[d for d in range(1,max_d+1) if np.array_equal(tokens[s-d:s],tokens[t-d:t])]
        if hits:
            prior.append((s,max(hits)))
    return sorted(prior,key=lambda a:(-a[1],-a[0]))[:width]


def audit(tokens,positions,classes,original):
    rng=np.random.default_rng(992060)
    chosen=positions[np.sort(rng.choice(len(positions),min(6,len(positions)),replace=False))]
    for t in chosen:
        where=np.searchsorted(positions,t)
        modified=tokens.copy()
        modified[t:]=(modified[t:]+217)%len(classes)
        remade=make_bank(modified,np.asarray([t]),classes)
        for key,data in original.items():
            observed=[(int(t-v[1]),int(v[2])) for v in data[where] if v[2]]
            assert observed==brute(tokens,t,key,data.shape[1]),(key,int(t))
            np.testing.assert_array_equal(remade[key][0],data[where])
    return len(chosen)


if __name__=="__main__":
    rng=np.random.default_rng(150519)
    for vocab in (4,29,512):
        s=rng.integers(vocab,size=2300,dtype=np.int32)
        c=np.arange(vocab)%3
        t=np.array([520,778,1089,1301,2080,2201])
        assert audit(s,t,c,make_bank(s,t,c))==6
    print("72 independent rank and future-mutation checks passed.")
