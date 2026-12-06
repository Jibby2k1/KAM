"""Evaluate the trained receiver when some causal memory slots have no legal record."""
import torch
from torch.nn import functional as F

from joint_factor_receiver import CAP, EPS
from stronger_receiver import FAR, HISTORY, NEAR, NEAR_SPAN


def visible_states(model, tokens, left, context, targets):
    end = tokens.size(1)-1
    start = end-context
    positions = torch.arange(start,end,device=tokens.device)[None,:]
    mask = (positions>=left[:,None]).long()
    output = model.model(input_ids=tokens[:,start:end],position_ids=positions,
                         attention_mask=mask,use_cache=False).last_hidden_state
    return output[:, -targets:]


def visible_cache(head, tokens, bank, states, embedded, left, lexical, gate):
    seq = tokens.size(1)
    targets = states.size(1)
    current = torch.arange(seq-targets,seq,device=tokens.device)[:,None]
    positions = torch.arange(1,seq-1,device=tokens.device)
    age = current-positions[None,:]
    legal = positions[None,None,:]>left[:,None,None]
    near = (age>0)&(age<=NEAR_SPAN)&legal
    far = (age>NEAR_SPAN)&legal
    rows = torch.arange(len(tokens),device=tokens.device)
    low = torch.maximum(positions-HISTORY,left[:,None])
    low = torch.minimum(low,positions)
    real = torch.arange(seq,device=tokens.device)[None,:]>=left[:,None]
    prefix = F.pad((embedded.float()*real[...,None]).cumsum(1),(0,0,1,0))
    mean = (prefix[:,positions]-prefix[rows[:,None],low])/(positions-low).clamp_min(1)[...,None]
    queries = F.normalize(head.query(states.float()).float(),dim=-1)
    keys = F.normalize(head.key(mean).float(),dim=-1)
    score = torch.bmm(queries,keys.transpose(1,2))
    near_at = score.masked_fill(~near,-torch.inf).topk(NEAR,dim=-1).indices
    far_at = score.masked_fill(~far,-torch.inf).topk(FAR,dim=-1).indices
    chosen = torch.cat((near_at,far_at),dim=-1)
    active = torch.cat((near.gather(-1,near_at),far.gather(-1,far_at)),dim=-1)
    vote = (10*score.gather(-1,chosen)).masked_fill(~active,-1e9).softmax(-1)*active

    old_loc, depth = bank.long().unbind(-1)
    valid = (depth>0)&(old_loc-depth>=left[:,None,None])&(old_loc<current)
    old = tokens[rows[:,None,None],old_loc.clamp(0,seq-1)]
    old_score = .70*depth-.35*(current-old_loc).clamp_min(1).float().log2()
    old_vote = old_score.masked_fill(~valid,-1e9).softmax(-1)*valid
    loc = chosen+1
    return dict(new=tokens[rows[:,None,None],loc],new_w=vote,new_valid=active,location=loc,
                old=old,old_w=old_vote,valid=valid,old_alpha=lexical*valid.any(-1),
                gate=gate*active.any(-1))


def add_votes(base, ids, amounts):
    return base.scatter_add(-1,ids,amounts)


def full_read(readout, lp, cache):
    """The original receiver on legal slots, with lexical fallback for empty sets."""
    base = lp.float().exp()
    ids, old = cache["new"], cache["old"]
    valid = cache["new_valid"]
    alpha = cache["old_alpha"].float()[...,None]
    gate = cache["gate"].float()[...,None]
    pos = torch.arange(ids.size(-1),device=lp.device)
    same = ids[..., :,None]==ids[...,None,:]
    active = valid & ~(same & valid[...,None,:] & (pos[:,None]>pos)).any(-1)
    retrieved = (same*cache["new_w"].float()[...,None,:]).sum(-1)*active
    lexical = add_votes((1-alpha)*base,old,alpha*cache["old_w"].float())
    expert = add_votes((1-CAP)*base,ids,CAP*retrieved)
    initial = (1-gate)*lexical+gate*expert

    lexical_on = lexical.gather(-1,ids)*active
    global_on = initial.gather(-1,ids)*active
    lex_mass = lexical_on.sum(-1,keepdim=True)
    global_mass = global_on.sum(-1,keepdim=True).clamp(0,1)
    conditional = global_on/global_mass.clamp_min(EPS)
    two = retrieved.topk(2,dim=-1).values
    entropy = -(retrieved*retrieved.clamp_min(EPS).log()).sum(-1)
    cues = torch.stack((lex_mass.squeeze(-1),global_mass.squeeze(-1),two[...,0],
                        two[...,0]-two[...,1],entropy/4,active.float().mean(-1),alpha.squeeze(-1)),-1)
    prices = torch.stack(((lexical_on/lex_mass.clamp_min(EPS)).clamp_min(EPS).log()/10,
                          retrieved.clamp_min(EPS).log()/10,
                          (pos+1).expand_as(ids).float()/len(pos),
                          conditional.clamp_min(EPS).log()/10),-1)
    extra = prices*cues[...,None,[2,4,5,6]]
    delta = readout.token_correction(torch.cat((prices,extra),-1)).squeeze(-1).float()
    odds = (2*torch.tanh(readout.set_correction(cues).float()/2)).exp()
    selected = conditional if readout.mode=="factorized" else retrieved
    votes = (selected.clamp_min(EPS).log()+delta).masked_fill(~active,-1e9).softmax(-1)*active
    if readout.mode=="factorized":
        denominator = 1+global_mass*(odds-1)
        outside = add_votes(initial,ids,-global_on)
        return add_votes(outside/denominator,ids,global_mass*odds*votes/denominator)
    adjusted_gate = gate*odds/(1+gate*(odds-1))
    adjusted_expert = add_votes((1-CAP)*base,ids,CAP*votes)
    return lexical+adjusted_gate*(adjusted_expert-lexical)
