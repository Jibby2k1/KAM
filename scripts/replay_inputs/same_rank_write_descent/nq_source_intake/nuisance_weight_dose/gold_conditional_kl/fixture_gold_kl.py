"""Invented numeric chain rule, native R replay, and protected scalar custody."""

from copy import deepcopy
from hashlib import sha256
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from fixture_weight_dose_score import ToyReader
from kam_live_token_factorial import LiveTokenAdapter
import scoring_role as custody
import score_weight_dose as scorer

from gold_kl import split_forward_kl, validate_scalar_decomposition
from gold_kl_custody import publish
from reread_gold_kl import STUDY, assert_nll, check_old_kl, input_order, reread


def close(actual, expected, tolerance=1e-12):
    assert abs(float(actual)-float(expected)) <= tolerance, (actual,expected)


def fails(call, text):
    try:
        call()
    except ValueError as problem:
        assert text in str(problem), problem
    else:
        raise AssertionError("invalid invented native case was admitted")


def analytical_cases():
    p=torch.tensor([[.5,.25,.25],[.60,.25,.15]],dtype=torch.float64)
    q=torch.tensor([[.5,.375,.125],[.40,.375,.225]],dtype=torch.float64)
    desired=torch.tensor([0,0])
    pieces=split_forward_kl(p.log(),q.log(),desired)
    close(pieces.total[0],log(4/3)/4)
    close(pieces.gold_event[0],0.)
    close(pieces.weighted_other[0],pieces.total[0])
    close(pieces.conditional_other[0],2*pieces.total[0])
    close(pieces.stock_other_mass[0],.5)
    close(pieces.stock_other_mass[1],.4)
    close(pieces.conditional_other[1],0.)
    close(pieces.gold_event[1],pieces.total[1])
    assert float(pieces.gold_event[1])>0
    dense=(p*(p.log()-q.log())).sum(-1)
    torch.testing.assert_close(pieces.total,dense,atol=1e-14,rtol=0.)
    reference=split_forward_kl(p.log(),p.log(),desired)
    assert bool((reference.total==0.).all()) and bool((reference.gold_event==0.).all())
    permutation=[1,2,0]
    permuted=split_forward_kl(p[:,permutation].log(),q[:,permutation].log(),torch.tensor([2,2]))
    torch.testing.assert_close(permuted.weighted_other,pieces.weighted_other,atol=1e-14,rtol=0.)
    saturated=torch.tensor([[0.,-1100.,-1101.],[-1100.,0.,-1101.]],dtype=torch.float64)
    result=split_forward_kl(saturated,saturated.flip(1),torch.tensor([0,2]))
    assert bool(torch.isfinite(result.total).all()) and bool((result.total>=0.).all())
    assert float(result.stock_other_mass[0])==0. and float(result.weighted_other[0])==0.
    assert result.stock_other_mass[1]==1.
    close(result.total[0],1101.)
    mixed=split_forward_kl(p.log().bfloat16(),q.log().bfloat16(),torch.tensor([1,2]))
    independently=scorer.forward_kl(p.log().bfloat16(),q.log().bfloat16())
    close(mixed.total.mean(),independently)
    validate_scalar_decomposition(mixed.means() | {"old_kl_absolute_error":0.})
    fails(lambda:split_forward_kl(p.log(),q.log(),torch.tensor([0,7])),"legal supplied gold")
    fails(lambda:assert_nll(-0.,0.),"NLL word")
    fails(lambda:check_old_kl(0.01,.02),"whole-vocabulary KL")


def toy_rows():
    output=[]
    for index in range(24):
        width=(2100 if index<12 else 4200)+index
        output.append({"id":sha256(f"invented KL article {index}".encode()).hexdigest(),
                       "width_band":custody.BANDS[index//12],"prompt_width":width,
                       "target":[4,7][:1+index%2],
                       "views":{"I":[-1],"S":[-1],"R":[1,(index%4)+2,3,4,7,9]}})
    return output


@torch.no_grad()
def old_scalar_tape(rows,archived,issued,model,reader,route):
    data=[]
    with scorer.freeze_route(archived,route,"cpu") as live:
        base=scorer.SealedUp(archived.up.weight.detach().bfloat16(),"cpu")
        pushes={name:scorer.SealedUp(issued[name],"cpu") for name in scorer.EDITS}
        for row in rows:
            prompt=torch.tensor(row["views"]["R"],dtype=torch.long)
            target=torch.tensor(row["target"],dtype=torch.long)
            stock,_=scorer.score_with_up(reader,live,base,prompt,target)
            untouched=reader(prompt,target)
            stored={name:row[name] for name in ("id","width_band")}
            stored.update(stock=[0.,0.,float(F.cross_entropy(stock.float(),target))],
                          untouched=[0.,0.,float(F.cross_entropy(untouched.float(),target))],edits={})
            for name,repeat in pushes.items():
                new,_=scorer.score_with_up(reader,live,repeat,prompt,target)
                stored["edits"][name]={"nll":[0.,0.,float(F.cross_entropy(new.float(),target))],
                                      "removed_kl":scorer.forward_kl(stock,new)}
            data.append(stored)
    return data


def generated_native():
    torch.manual_seed(271)
    model=ToyReader().eval().requires_grad_(False)
    archived=LiveTokenAdapter(4,"top4-silu",934).eval().requires_grad_(False)
    with torch.no_grad():
        archived.up.weight.copy_(torch.arange(archived.up.weight.numel()).reshape_as(archived.up.weight)/1024)
        archived.query_out.weight.copy_(torch.randn_like(archived.query_out.weight)/8)
    stock=archived.up.weight.detach().bfloat16().contiguous()
    issued={name:stock.clone() for name in scorer.EDITS}
    for index,name in enumerate(scorer.EDITS):
        issued[name][0,index]=(stock[0,index].double() + (-.05 if name.endswith("-minus") else .05)).bfloat16()
    raw_read=scorer.archived_score.scoring_function(model,model.model.block,lambda:torch.autocast("cpu",dtype=torch.bfloat16))
    prompted=[]
    def checked_read(prompt,target,adapter=None):
        assert bool((prompt>=0).all())  # The generated I and S inputs would fail.
        prompted.append(prompt.numel())
        return raw_read(prompt,target,adapter)
    rows=toy_rows()
    for route in scorer.ROUTES:
        baseline=old_scalar_tape(rows,archived,issued,model,checked_read,route)
        prompted.clear()
        replay,details=reread(rows,baseline,archived,issued,model,checked_read,route,device="cpu")
        assert details["native_b1_count"]==len(prompted)==194 and details["archived_nll_words_exact"]==192
        assert details["archived_whole_kl_words_exact"]==144 and details["answer_token_rows"]==36
        assert details["stock_canary_prompt_widths"]==[2100,4223] and len(replay)==24
        assert all(row["id"]==item["id"] and row["width_band"]==item["width_band"]
                   and row["replay"]["untouched_nll"]==item["untouched"][2]
                   and set(row["edits"])==set(scorer.EDITS) for row,item in zip(replay,baseline,strict=True))
        changed=deepcopy(baseline)
        changed[0]["stock"][2]+=0.001
        fails(lambda:reread(rows,changed,archived,issued,model,checked_read,route,device="cpu"),"NLL word changed")
        changed=deepcopy(baseline)
        changed[0]["edits"][scorer.EDITS[0]]["removed_kl"]+=0.001
        fails(lambda:reread(rows,changed,archived,issued,model,checked_read,route,device="cpu"),"whole-vocabulary KL")
        fails(lambda:input_order(rows,baseline[::-1]),"exact ordering")
        assert not model.model.block._forward_hooks
    with TemporaryDirectory() as directory:
        case=Path(directory)/"toy-reread"
        pinned=publish(case,{"study":STUDY,"generated":True},replay)
        assert {path.name for path in case.iterdir()}=={"execution.safe.json","kl-components.private.json"}
        info=custody.read_json(case/"execution.safe.json",pinned)
        assert "records" not in info
        tape=custody.read_json(case/"kl-components.private.json",info["tape_sha256"])
        assert tape["records"]==replay
        fails(lambda:publish(case,{"study":STUDY,"generated":True},replay),"fresh protected")


if __name__=="__main__":
    torch.set_num_threads(1)
    analytical_cases()
    generated_native()
    print("Invented R-only KL chain, other-token redistributions, both native archived routes and protected scalar replay passed.")
