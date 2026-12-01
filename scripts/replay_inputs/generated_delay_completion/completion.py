"""Infer generated copy delays from noisy answer tokens and test unseen codes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ALL=[(h,l) for h in range(4) for l in range(8)]
KNOWN=[pair for pair in ALL if pair[0] != pair[1]//2]
HELD=[pair for pair in ALL if pair not in KNOWN]
RECTANGLES=np.array([[(KNOWN.index((h,y)),KNOWN.index((x,y)),KNOWN.index((x,l)))
                      for x,y in ALL if {(h,y),(x,y),(x,l)} <= set(KNOWN)] for h,l in HELD])
BUDGETS=(1,2,4,8,16)
NOISE=(0.,.15,.30)
N=256


def wire(x):
    return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def sha(data):
    return sha256(data).hexdigest()


def lag(codes):
    return np.asarray([8*h+l for h,l in codes])


def design(codes):
    high=np.eye(4)[[h for h,l in codes]][:,1:]
    low=np.eye(8)[[l for h,l in codes]]
    return np.concatenate((high,low),axis=1)


def predictions(training_context, answers):
    assert training_context.shape[:-1]==answers.shape and training_context.shape[1]==len(KNOWN)
    votes=(training_context==answers[...,None]).sum(axis=-2)
    local=np.argmax(votes,axis=-1)
    backup=np.argmax(votes.sum(axis=1),axis=-1)
    cells=local[:,RECTANGLES]
    estimates=cells[...,0]-cells[...,1]+cells[...,2]
    median=np.floor(np.median(estimates,axis=-1)).astype(np.int64)
    coeff=local@np.linalg.pinv(design(KNOWN)).T
    regression=np.rint(coeff@design(HELD).T).astype(np.int64)
    return local,{"categorical":np.broadcast_to(backup[:,None],(len(votes),len(HELD))),
                  "compositional_median":median.clip(0,31),"compositional_ls":regression.clip(0,31)}


def address_read(context,predict,offset=0):
    # Map through absolute positions, then convert back to the unchanged physical lag.
    absolute_last=79+offset
    target_position=absolute_last-(4+predict)
    relative_lag=absolute_last-target_position-4
    ids=np.broadcast_to(relative_lag[...,None,None], (*context.shape[:3],1))
    return np.take_along_axis(context,ids,axis=-1)[...,0]


def fixture():
    assert len(HeldSet:=set(HELD))==8 and len(KNOWN)==24 and not (HeldSet&set(KNOWN))
    assert RECTANGLES.shape==(8,12,3) and np.linalg.matrix_rank(design(KNOWN))==11
    d=lag(KNOWN)[RECTANGLES]
    assert np.array_equal(d[...,0]-d[...,1]+d[...,2],np.repeat(lag(HELD)[:,None],12,axis=1))
    neutral=np.zeros((1,24,2,32),dtype=np.uint8)
    wanted=lag(KNOWN)
    for i,t in enumerate(wanted):
        neutral[:,i,:,t]=1
    recovered, result=predictions(neutral,np.ones((1,24,2),dtype=np.uint8))
    assert np.array_equal(recovered[0],wanted) and np.array_equal(result["compositional_median"][0],lag(HELD))
    assert np.array_equal(result["compositional_ls"][0],lag(HELD))
    marker=np.arange(32)[None,None,None,:]
    packed=np.broadcast_to(marker,(1,8,4,32))
    for offset in (0,193,-241):
        assert np.array_equal(address_read(packed,lag(HELD)[None,:],offset)[0,:,0],lag(HELD))
    print("Checked all 96 rectangles, rank 11, answer-only lag estimator, and shifted reads.")


def simulate(output):
    fixture()
    tr=np.random.default_rng(7531191)
    te=np.random.default_rng(7531207)
    original=tr.integers(0,8,(N,len(KNOWN),max(BUDGETS),32),dtype=np.uint8)
    held_context=te.integers(0,8,(N,len(HELD),128,32),dtype=np.uint8)
    gold=address_read(held_context,np.broadcast_to(lag(HELD),(N,len(HELD))))
    true=np.take_along_axis(original,lag(KNOWN)[None,:,None,None],axis=-1)[...,0]
    corrupt=tr.integers(1,8,size=true.shape,dtype=np.uint8)
    thresh=tr.random(true.shape)
    compare={}
    panels={}
    for error in NOISE:
        label=np.where(thresh<error,(true+corrupt)%8,true)
        for size in BUDGETS:
            modes,proposals=predictions(original[:,:,:size],label[:,:,:size])
            body={"known_exact_address":float((modes==lag(KNOWN)).mean()),"methods":{}}
            for name, lags in proposals.items():
                yes=lags==lag(HELD)
                a=address_read(held_context,lags)
                assert np.array_equal(a,address_read(held_context,lags,193))
                assert np.array_equal(a,address_read(held_context,lags,-241))
                body["methods"][name]={"held_exact_address":float(yes.mean()),
                                       "all_eight_exact":float(yes.all(1).mean()),
                                       "held_answer_accuracy":float((a==gold).mean()),
                                       "absolute_address_error":float(abs(lags-lag(HELD)).mean())}
                if (error,size)==(.15,16):
                    compare[name]=yes.all(1).astype(np.int8)
            panels[f"{error:.2f}-{size}"]=body
    d=compare["compositional_median"]-compare["categorical"]
    draws=np.random.default_rng(8759184).integers(0,N,(8192,N))
    ci=np.quantile(d[draws].mean(axis=-1),(.025,.975)).tolist()
    primary={"exact_all_eight":float(compare["compositional_median"].mean()),
             "delta":float(d.mean()),"interval":ci}
    primary["passed"]=primary["exact_all_eight"]>=.80 and primary["delta"]>=.70 and ci[0]>0
    show={"protocol_sha256":sha((HERE/"protocol.json").read_bytes()),"numpy":np.__version__,
          "input_sha256":{"fit_context":sha(original.tobytes()),"held_context":sha(held_context.tobytes()),
                           "noise_rank":sha(thresh.tobytes()),"noise_replacement":sha(corrupt.tobytes())},
          "known_count":len(KNOWN),"held_count":len(HELD),"streams":N,"panels":panels,
          "additive_seen_rank":11,"primary":primary,"matched_offsets_exact":True}
    with output.open("xb") as stream:
        stream.write(wire(show))
    print(primary,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.fixture:
        fixture()
    else:
        simulate(a.output)
