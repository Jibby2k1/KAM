"""Run the frozen matched-anchor policy with lazily advanced native caches."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_stronger import read, sha, write
from nasa_anchored_feedback import paired
from nasa_block_feedback import DECAY
from nasa_block_restore import BLOCKS, N
from score_nasa_natural import nll, substitutions
from stronger_receiver import native_states


class Branch:
    def __init__(self,model,text):
        self.model=model
        self.text=text
        self.cache=None
        self.offset=0
        self.calls=0
        self.prefill=0
        self.catchup=0

    def through(self,end):
        assert self.offset < end
        width=end-self.offset
        position=torch.arange(self.offset,end,device=self.text.device)[None,:]
        out=self.model.model(input_ids=self.text[:,self.offset:end],
              position_ids=position,past_key_values=self.cache,use_cache=True)
        if self.cache is None:
            self.prefill+=width
        else:
            self.catchup+=width-1
        self.calls+=1
        self.cache=out.past_key_values
        self.offset=end
        assert self.cache.get_seq_length()==end
        logits=self.model.lm_head(out.last_hidden_state[:,-1]).float()
        return logits.log_softmax(-1)


def action_inputs(intact,other):
    start=intact.size(1)-257
    edges=np.linspace(0,start,BLOCKS+1,dtype=int)
    fake=torch.cat((other[:,:start],intact[:,start:]),dim=1)
    result=[]
    for l,r in zip(edges[:-1],edges[1:],strict=True):
        x=fake.clone()
        x[:,l:r]=intact[:,l:r]
        result.append(x)
    return result


def stream(model,inputs,selected_budget):
    first=inputs[0].size(1)-N
    anchor=len(inputs)-1
    state=[0. for _ in inputs]
    branches=[Branch(model,x) for x in inputs]
    actions,probes,scores,observed=[],[],[],[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    mem_start=torch.cuda.memory_allocated()
    start=perf_counter()
    for t in range(N):
        if selected_budget:
            choose=max(range(len(state)),key=lambda a:(state[a],a))
            probe=t%anchor if choose==anchor else choose
            required=(anchor,probe)
        else:
            choose=anchor
            required=(anchor,)
        end=first+t
        prediction={action:branches[action].through(end) for action in required}
        # Reveal the next token only after both context log probabilities exist.
        token_id=inputs[0][0,end].item()
        detail={a:-values[0,token_id].item() for a,values in prediction.items()}
        if selected_budget:
            state=[DECAY*s for s in state]
            state[probe]+=(1-DECAY)*(detail[anchor]-detail[probe])
            probes.append(probe)
        scores.append(detail[choose])
        actions.append(choose)
        observed.append(detail)
    torch.cuda.synchronize()
    elapsed=perf_counter()-start
    memory=torch.cuda.max_memory_allocated()-mem_start
    return dict(actions=actions,probes=probes,loss=scores,observed=observed,seconds=elapsed,
                cache_bytes=memory,input_positions=sum(b.offset for b in branches),
                calls=sum(b.calls for b in branches),warm_positions=sum(b.prefill for b in branches),
                catchup_positions=sum(b.catchup for b in branches))


@torch.inference_mode()
def run(root,source_dir,replica,out):
    source=source_dir/"CRPT_SOURCE.json"
    records=read(source)
    tape=source_dir/"CRPT_HELD.npz"
    ref=read(replica)
    assert ref["source"]==sha(source) and records["tape"]==sha(tape)
    cert=read(root/"CHECKPOINT_VERIFIED.json")
    assert records["tokenizer"]==cert["files"]["tokenizer.json"]
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    with np.load(tape,allow_pickle=False) as a:
        text=torch.as_tensor(a["tokens"].astype(np.int64),device="cuda")
        hosts=a["hosts"]
    half=np.asarray([records["records"][h]["half"] for h in hosts])
    _,donors,groups=substitutions(hosts,half)
    assert groups==ref["groups"]
    chosen=[]
    for fold in ("2026H1","2026H2"):
        names=sorted({h for h in hosts if records["records"][h]["half"]==fold})[:2]
        chosen.extend(int(np.flatnonzero(hosts==h)[0]) for h in names)
    records=[]
    for i in chosen:
        x=text[i:i+1]
        y=x[:,-N:]
        alternatives=action_inputs(x,text[donors[i]:donors[i]+1])
        baseline=torch.stack([nll(model,native_states(model,a,a.size(1)-1,N),y)
                              for a in alternatives],dim=-1)
        expected,actions,_,_=paired(baseline)
        live=stream(model,alternatives,True)
        static=stream(model,alternatives,False)
        expected_actions=actions[0].tolist()
        all_scores=baseline[0].tolist()
        err=[abs(loss-all_scores[t][a]) for t,row in enumerate(live["observed"])
             for a,loss in row.items()]
        records.append(dict(report=str(hosts[i]),expected=expected[0].tolist(),
            expected_actions=expected_actions,live=live,recency=static,observation_error=err,
            same_actions=sum(a==b for a,b in zip(expected_actions,live["actions"],strict=True))))
    write(out/"CRPT_ANCHORED_STREAM.json",dict(checkpoint=sha(root/"CHECKPOINT_VERIFIED.json"),
        source=sha(source),replica=sha(replica),code=sha(Path(__file__)),
        protocol=sha(out/"CRPT_ANCHORED_STREAM.md"),records=records,
        device=torch.cuda.get_device_name(0)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","replica","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    run(a.root,a.source,a.replica,a.out)
