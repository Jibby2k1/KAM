"""Matched payload interventions on the original record-retrieval fit tape."""
from hashlib import sha256
import numpy as np

REGIMES=("historical","balanced","anchor","iid_dose","iid_full")
BALANCED=np.array([i for i in range(16) if i.bit_count()==2],dtype=np.uint8)


def physical_values(view):
    words,_,_,_,positions=view
    return np.take_along_axis(words[:,:,0],positions,axis=-1)[:,0]-48


def bits(codes):
    return (codes[:,None] >> np.arange(4,dtype=np.uint8)[None,:]) & 1


def layout_sha(view):
    words,_,gold,sham,slots=view
    blank=words.copy()
    np.put_along_axis(blank,slots[:,:,None,:],0,axis=-1)
    return sha256(blank.tobytes()+gold.tobytes()+sham.tobytes()+slots.tobytes()).hexdigest()


def plan(n,seed):
    rng=np.random.default_rng(seed+877410)
    # The smoke tape also divides evenly into the full assignment census.
    assert n%128==0
    order=rng.permutation(n)
    dose=order[:n//8]
    rest=order[n//8:]
    result={}
    for group in (dose,rest):
        choices=np.tile(np.arange(16,dtype=np.uint8),len(group)//16)
        rng.shuffle(choices)
        result[len(group)]=choices
    all_cases=np.empty(n,dtype=np.uint8)
    all_cases[dose]=result[len(dose)]
    all_cases[rest]=result[len(rest)]
    balanced=np.resize(BALANCED,n).copy()
    rng.shuffle(balanced)
    anchor=np.resize(np.array([0,15],dtype=np.uint8),len(dose)).copy()
    rng.shuffle(anchor)
    return {"dose":dose,"all_cases":all_cases,"balanced":balanced,"anchor":anchor}


def alter(view,regime,assignment):
    words,original_label,gold,sham,slots=view
    n=len(words)
    assert words.shape[1]==1
    dose=assignment["dose"]
    if regime=="historical":
        return view
    edits=words.copy()
    if regime=="balanced":
        indices=np.arange(n)
        new=bits(assignment["balanced"])
    elif regime=="iid_full":
        indices=np.arange(n)
        new=bits(assignment["all_cases"])
    elif regime=="iid_dose":
        indices=dose
        new=bits(assignment["all_cases"][dose])
    elif regime=="anchor":
        indices=dose
        new=bits(assignment["anchor"])
    else:
        raise ValueError(regime)
    rows=indices[:,None]
    physical=slots[indices,0]
    edits[rows,0,0,physical]=48+new
    edits[rows,0,1,physical]=49-new
    label=original_label.copy()
    label[indices,0,:]=edits[indices,0,:,gold[indices,0]]-48
    assert np.array_equal(label[:,:,0]+label[:,:,1],np.ones(label.shape[:2]))
    return edits,label,gold,sham,slots


def audit(base,variant,regime,assignment):
    assert layout_sha(base)==layout_sha(variant)
    n=len(base[0])
    val=physical_values(variant)
    code=(val*np.array([1,2,4,8],dtype=np.uint8)).sum(1,dtype=np.int64)
    changed=(val!=physical_values(base)).any(1)
    expected=(len(assignment["dose"]) if regime in ("anchor","iid_dose") else
              (0 if regime=="historical" else n))
    altered=np.flatnonzero(changed)
    assert changed.sum()<=expected
    if regime in ("anchor","iid_dose"):
        assert np.isin(altered,assignment["dose"]).all()
    if regime=="balanced":
        assert np.isin(code,BALANCED).all()
    if regime=="iid_full":
        assert np.array_equal(np.bincount(code,minlength=16),[n//16]*16)
    if regime=="iid_dose":
        idx=assignment["dose"]
        assert np.array_equal(np.bincount(code[idx],minlength=16),[len(idx)//16]*16)
    if regime=="anchor":
        idx=assignment["dose"]
        counts=np.bincount(code[idx],minlength=16)
        assert counts[0]==counts[15]==len(idx)//2
    return {"assignment_counts":np.bincount(code,minlength=16).tolist(),
            "changed_layouts":int(changed.sum()),"scheduled_layouts":expected,
            "payload_label_totals":np.bincount(variant[1].reshape(-1),minlength=2).tolist()}
