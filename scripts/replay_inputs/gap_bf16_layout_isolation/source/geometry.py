"""Exact teacher-forced positions and all-layer Boolean key accessibility."""
from contextlib import nullcontext
from dataclasses import dataclass
from math import fsum
import numpy as np

from common import require


@dataclass
class Batch:
    ids: object
    positions: object
    valid: object
    local_keys: object
    target_rows: object
    target_positions: object
    gold: object
    counts: tuple
    contexts: tuple


def build(torch, rows, width, pad, device, keep=32):
    n=len(rows)
    seqs=[]; offsets=[]; targets=[]; ns=[]; cs=[]; batch_row=[]; at=[]
    for i,row in enumerate(rows):
        left,word=row["context"],row["target"]
        seq=left+word[:-1]
        require(left and word and len(seq)<=width,"Teacher-forced shape or nonempty sequence changed")
        prefix=width-len(seq)
        seqs.append([pad]*prefix+seq)
        offsets.append(prefix)
        cs.append(len(left))
        ns.append(len(word))
        batch_row.extend([i]*len(word))
        at.extend(range(prefix+len(left)-1,prefix+len(seq)))
        targets.extend(word)
    ids=torch.tensor(seqs,dtype=torch.long,device=device)
    p=torch.arange(width,device=device)
    valid=p[None,:]>=torch.tensor(offsets,device=device)[:,None]
    positions=(valid.long().cumsum(-1)-1).clamp_min(0)
    guard=(torch.tensor(cs,device=device)-keep).clamp_min(0)
    local=valid & (positions>=guard[:,None])
    target_rows=torch.tensor(batch_row,device=device,dtype=torch.long)
    target_positions=torch.tensor(at,device=device,dtype=torch.long)
    gold=torch.tensor(targets,device=device,dtype=torch.long)
    require(n==ids.shape[0] and ids.shape==valid.shape and len(targets)==len(at),
            "Wrong tensor or scoring index shape")
    return Batch(ids,positions,valid,local,target_rows,target_positions,gold,tuple(ns),tuple(cs))


def mask(torch, keys):
    length=keys.shape[1]
    p=torch.arange(length,device=keys.device)
    return ((p[None,:]<=p[:,None])[None,None,:,:] & keys[:,None,None,:]).contiguous()


class Decoder:
    def __init__(self,torch,model,stack,precision=nullcontext):
        self.torch,self.model,self.stack,self.precision=torch,model,stack,precision

    def hidden(self,batch,mode,override=None,stock=False):
        require(mode in ("full","local") and (not stock or mode=="full"),"Wrong attention condition")
        valid=batch.valid if mode=="full" else batch.local_keys
        with self.torch.inference_mode(),self.precision():
            self.stack.reset()
            self.stack.context(valid,False)
            try:
                attention=valid if stock else mask(self.torch,valid)
                tensor=batch.ids if override is None else override
                return self.model.model(input_ids=tensor, attention_mask=attention,position_ids=batch.positions,
                                        use_cache=False).last_hidden_state
            finally:
                self.stack.reset()

    def logits(self,batch,mode,override=None,dense=False,stock=False):
        with self.torch.inference_mode(),self.precision():
            hidden=self.hidden(batch,mode,override,stock)
            if dense:
                return self.model.lm_head(hidden)[batch.target_rows,batch.target_positions]
            states=hidden[batch.target_rows,batch.target_positions]
            return self.model.lm_head(states)

    def reduce(self,logits,gold):
        z=logits.float()
        truth=z.gather(1,gold[:,None]).squeeze(1)
        nll=self.torch.logsumexp(z,dim=1)-truth
        predictions=self.torch.argmax(z,dim=1)
        return nll,predictions

    def evaluate(self,batch,mode):
        with self.torch.inference_mode():
            nll,pred=self.reduce(self.logits(batch,mode),batch.gold)
            values=nll.detach().cpu().tolist()
            correct=(pred==batch.gold).detach().cpu().tolist()
        begin=0
        report=[]
        for size,ctx in zip(batch.counts,batch.contexts,strict=True):
            end=begin+size
            hit=sum(correct[begin:end])
            loss=fsum(values[begin:end])
            require(np.isfinite(loss) and loss>=-1e-5,"Invalid token negative log-likelihood")
            report.append({"target_tokens":size,"context_tokens":ctx,"word_nll":max(0.,loss),
                           "greedy_word":int(hit==size),"greedy_tokens":hit})
            begin=end
        require(begin==len(values),"Packed target rows were lost")
        return report


def raw_equal(torch,lhs,rhs):
    if lhs.dtype==torch.bfloat16:
        return torch.equal(lhs.contiguous().view(torch.int16),rhs.contiguous().view(torch.int16))
    return torch.equal(lhs.float().contiguous().view(torch.int32),rhs.float().contiguous().view(torch.int32))


def structural_fixture(torch,batch,rows):
    masks=[mask(torch,c) for c in (batch.valid,batch.local_keys)]
    ensure=lambda cond: require(cond,"Generated all-layer teacher-forcing geometry differs")
    shape=batch.ids.shape
    ensure(masks[0].dtype==masks[1].dtype==torch.bool and
           masks[0].shape==masks[1].shape==(shape[0],1,shape[1],shape[1]) and
           masks[0].is_contiguous() and masks[1].is_contiguous())
    c=0
    for j,row in enumerate(rows):
        a,t=len(row["context"]),len(row["target"])
        left=shape[1]+1-a-t
        at=list(range(left+a-1,shape[1]))
        full=batch.valid[j].cpu().tolist()
        restricted=batch.local_keys[j].cpu().tolist()
        ensure(full==[False]*left+[True]*(shape[1]-left))
        ensure(restricted==[False]*(left+max(0,a-32))+[True]*(shape[1]-left-max(0,a-32)))
        ensure(batch.positions[j,left:].cpu().tolist()==list(range(shape[1]-left)))
        ensure(batch.target_positions[c:c+t].cpu().tolist()==at and
               batch.target_rows[c:c+t].cpu().tolist()==[j]*t and batch.gold[c:c+t].cpu().tolist()==row["target"])
        for x in range(shape[1]):
            for k,x_mask in enumerate(masks):
                expected=[y<=x and (full if k==0 else restricted)[y] for y in range(shape[1])]
                ensure(x_mask[j,0,x].cpu().tolist()==expected)
        if a<=32:
            ensure(torch.equal(masks[0][j],masks[1][j]))
        c+=t


def canary(decoder,rows,width,pad,device,cfg):
    torch=decoder.torch
    with torch.inference_mode():
        batch=build(torch,rows,width,pad,device)
        structural_fixture(torch,batch,rows)
        no_keys=batch.valid & ~batch.local_keys
        mutated=batch.ids.clone()
        mutated[no_keys]=(mutated[no_keys]%47)+100
        require(bool(no_keys.any()) and torch.equal(mutated!=batch.ids,no_keys),"Wrong hidden prefix intervention")
        audit={}
        for mode in ("full","local"):
            fast=decoder.logits(batch,mode)
            full_head=decoder.logits(batch,mode,dense=True)
            require(fast.dtype==full_head.dtype,"Gathered and full-vocabulary reference dtypes diverge")
            nll,pred=decoder.reduce(fast,batch.gold)
            exact_nll=-torch.log_softmax(fast.float(),dim=1)[torch.arange(len(nll),device=batch.gold.device),batch.gold]
            dense_nll=-torch.log_softmax(full_head.float(),dim=1)[torch.arange(len(nll),device=batch.gold.device),batch.gold]
            reduce_delta=float((nll-exact_nll).abs().max())
            dense_delta=float((nll-dense_nll).abs().max())
            require(bool(torch.isfinite(nll).all() and torch.isfinite(dense_nll).all()) and
                    reduce_delta<=cfg["same_logits_fp32_token_nll_error_max"] and
                    dense_delta<=cfg["dense_projection_token_nll_error_max"] and
                    torch.equal(pred,full_head.float().argmax(1)),"Gathered head/FP32 likelihood reference gate missed")
            audit[mode]={"target_positions":len(nll),"same_greedy_all_vs_dense":True,
                         "logits_dtype":str(fast.dtype),
                         "independent_fp32_max_token_nll_delta":reduce_delta,"dense_head_max_token_nll_delta":dense_delta,
                         "gathered_dense_raw_equal":raw_equal(torch,fast,full_head)}
        original=decoder.logits(batch,"local")
        changed=decoder.logits(batch,"local",override=mutated)
        require(raw_equal(torch,original,changed),"Hidden prefix can affect local raw vocabulary logits")
        full=decoder.logits(batch,"full")
        changed_full=decoder.logits(batch,"full",override=mutated)
        require(not raw_equal(torch,full,changed_full),"Generated mutation has no positive full-path control")
        stock=decoder.logits(batch,"full",stock=True)
        full_nll,full_pred=decoder.reduce(full,batch.gold)
        stock_nll,stock_pred=decoder.reduce(stock,batch.gold)
        require(torch.equal(full_pred,stock_pred) and
                float((full_nll-stock_nll).abs().max())<=cfg["dense_projection_token_nll_error_max"],
                "Explicit full mask disagrees with original left padded full path")
        # Mutation at the final physical token is after every row's first predecessor
        # for those targets with multiple subtokens.
        changed_last=batch.ids.clone()
        changed_last[:,-1]=(changed_last[:,-1]%47)+100
        prior=batch.target_positions<width-1
        require(bool(prior.any()),"No generated future-position causal check")
        for mode in ("full","local"):
            a=decoder.logits(batch,mode)
            b=decoder.logits(batch,mode,override=changed_last)
            require(raw_equal(torch,a[prior],b[prior]),"Later gold teacher-force token reached an earlier predecessor")
    return {"left_pad_and_all_key_positions_exact":True,"hidden_prefix_mutation_bits_exact_locally":True,
            "full_responds_to_mutation":True,"future_gold_causal_isolation":True,
            "full_stock_exact_greedy":True,"projection_checks":audit,
            "full_stock_token_nll_delta":float((full_nll-stock_nll).abs().max())}
