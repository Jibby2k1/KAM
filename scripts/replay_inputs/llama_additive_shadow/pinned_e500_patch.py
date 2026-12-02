"""An actual Llama projection-output intervention with an audited six-slot edit."""
from contextlib import AbstractContextManager
from dataclasses import dataclass
from math import fsum, isfinite, sqrt

import torch


CHANNELS = {'k': ('k',), 'v': ('v',), 'kv': ('k', 'v')}
TOKENS = 6
FACTOR = 3
ENERGY_KEYS = ('authentic_delta_sq', 'sham_delta_sq', 'authentic_host_sq', 'sham_host_sq')


def need(flag, tag):
    if not bool(flag):
        raise ValueError(tag)


def bits(a, b):
    """Exact float/tensor bits including signed zero."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@dataclass(frozen=True)
class Coordinates:
    mask: torch.Tensor
    padded: torch.Tensor

    @classmethod
    def from_geometry(cls, mask, live, protected, valid):
        same = (mask.shape == live.shape == protected.shape == valid.shape and mask.ndim == 2
                and all(x.dtype == torch.bool for x in (mask, live,protected,valid)))
        need(same and (mask.sum(1)==TOKENS).all() and not (mask&(~live|~valid|protected)).any(),
             'e500-exact-six-visible-old-source-slots')
        batch, _ = mask.shape
        ordered = torch.nonzero(mask, as_tuple=False).reshape(batch, TOKENS, 2)
        need(torch.equal(ordered[:,:,0],torch.arange(batch,device=mask.device)[:,None].expand(batch,TOKENS))
             and (ordered[:,1:,1]>ordered[:,:-1,1]).all(), 'e500-exact-ordered-six-positions')
        return cls(mask, ordered[:,:,1])

    def extract(self, full):
        need(isinstance(full,torch.Tensor) and full.ndim==3 and full.shape[:2]==self.mask.shape and
             full.device==self.mask.device, 'e500-native-projection-return-shape')
        ix=self.padded.unsqueeze(2).expand(-1,-1,full.shape[2])
        return full.gather(1,ix)

    def place(self, full, new):
        ix=self.padded.unsqueeze(2).expand(-1,-1,full.shape[2])
        need(new.dtype==full.dtype and new.shape==ix.shape and new.device==full.device,
             'e500-native-patch-shape-and-dtype')
        return full.scatter(1,ix,new)


class ProjectionCapture(AbstractContextManager):
    """Real Q/K/V forward hooks. Capture and shadow retain no permanent model state."""

    def __init__(self, llama, layers, coords, *, action, channels='kv', donor=None,
                 delta=None, shadow=False):
        self.decoder=llama.model
        self.layers=tuple(layers)
        self.coords=coords
        self.action=action
        self.channels=CHANNELS[channels]
        self.donor=donor
        self.auth_delta=delta
        self.shadow=shadow
        self.calls={}
        self.payload={}
        self.changes={}
        self.pre_dose={}
        self.delivered={}
        self.host_energy={}
        self.full={}
        self.oval={}
        self.handles=[]
        config=llama.config
        need(config.model_type=='llama' and config._attn_implementation=='sdpa' and not llama.training
             and self.layers==tuple(sorted(set(self.layers))) and self.layers
             and all(type(i) is int and 0<=i<len(self.decoder.layers) for i in self.layers)
             and action in ('capture','authentic','sham','identity'), 'e500-real-Llama-SDPA-and-hook-layers')
        self.projection_sizes={
            'q': config.num_attention_heads*getattr(config,'head_dim',config.hidden_size//config.num_attention_heads),
            'k': config.num_key_value_heads*getattr(config,'head_dim',config.hidden_size//config.num_attention_heads),
            'v': config.num_key_value_heads*getattr(config,'head_dim',config.hidden_size//config.num_attention_heads),
        }
        self.expected={(i,n) for i in self.layers for n in ('q','k','v')}
        self.changed={(i,n) for i in self.layers for n in self.channels}
        if action=='authentic':
            need(type(donor) is dict and self.changed<=donor.keys() and delta is None,'e500-authentic-captured-donor')
        if action=='sham':
            need(donor is None and type(delta) is dict and set(delta)==self.changed,'e500-exact-authentic-input-delta-roster')

    def __enter__(self):
        try:
            for i in self.layers:
                attention=self.decoder.layers[i].self_attn
                for channel in ('q','k','v'):
                    module=getattr(attention,channel+'_proj')
                    need(isinstance(module,torch.nn.Linear) and module.out_features==self.projection_sizes[channel],
                         'e500-real-projection-module-topology')
                    self.handles.append(module.register_forward_hook(self.make_hook(i,channel)))
                if self.shadow:
                    self.handles.append(attention.o_proj.register_forward_pre_hook(self.capture_read(i)))
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __exit__(self,*error):
        self.close()
        if error[0] is None:
            need(self.calls.keys()==self.expected and all(n==1 for n in self.calls.values()),
                 'e500-exact-one-QKV-call-per-layer')
        return False

    def capture_read(self,layer):
        def pre_hook(_module,args):
            need(layer not in self.oval and len(args)==1 and args[0].ndim==3,
                 'e500-attention-value-contraction-actual-O-input')
            self.oval[layer]=args[0].detach().clone()
        return pre_hook

    def make_hook(self,layer,channel):
        def hook(_module,_inputs,output):
            key=(layer,channel)
            self.calls[key]=self.calls.get(key,0)+1
            need(self.calls[key]==1 and output.shape[-1]==self.projection_sizes[channel] and
                 output.is_floating_point(), 'e500-actual-projection-output-replayed-once')
            if self.shadow:
                self.full[(layer,channel,'in')]=output.detach().clone()
            if self.action=='capture':
                if channel in ('k','v'):
                    self.payload[key]=self.coords.extract(output).detach().clone()
                return None
            if key not in self.changed:
                if self.shadow:
                    self.full[(layer,channel,'out')]=self.full[(layer,channel,'in')]
                return None
            host=self.coords.extract(output)
            if self.action=='identity':
                result=self.coords.place(output,host)
            elif self.action=='authentic':
                native=self.donor[key]
                need(native.shape==host.shape and native.dtype==host.dtype and native.device==host.device,
                     'e500-authentic-exact-owner-donor-shape')
                exact_host=host.double()
                d=native.double()-exact_host
                self.changes[key]=d
                self.pre_dose[key]=d.square().sum((1,2))
                self.delivered[key]=self.pre_dose[key]
                self.host_energy[key]=exact_host.square().sum((1,2))
                result=self.coords.place(output,native)
            else:
                d=self.auth_delta[key]
                need(host.shape==d.shape and d.dtype==torch.float64 and host.device==d.device,'e500-same-authentic-dose')
                rolled=torch.roll(d,shifts=FACTOR,dims=1)
                exact_host=host.double()
                replacement=(exact_host+rolled).to(host.dtype)
                self.pre_dose[key]=rolled.square().sum((1,2))
                self.delivered[key]=(replacement.double()-exact_host).square().sum((1,2))
                self.host_energy[key]=exact_host.square().sum((1,2))
                result=self.coords.place(output,replacement)
            if self.shadow:
                self.full[(layer,channel,'out')]=result.detach().clone()
            return result
        return hook


def dose(authentic, sham):
    """Aggregate paired block dosage before and after native dtype cast."""
    need(authentic.pre_dose.keys()==sham.pre_dose.keys() and authentic.pre_dose.keys(), 'e500-dose-complete-channel-blocks')
    case_ratios=[]
    jitter=0.
    zero=0
    channel_totals={}
    for key in authentic.pre_dose:
        pre_auth,pre_sham=authentic.pre_dose[key],sham.pre_dose[key]
        real_auth,real_sham=authentic.delivered[key].sqrt(),sham.delivered[key].sqrt()
        ratio=torch.where(real_auth>0,(real_sham-real_auth).abs()/real_auth,
                          torch.where(real_sham==0,0.,float('inf')))
        scaled=(pre_auth-pre_sham).abs()/pre_auth.clamp_min(1e-300)
        jitter=max(jitter,float(scaled.max()))
        need(torch.isfinite(pre_auth).all() and torch.isfinite(pre_sham).all() and
             torch.isfinite(real_auth).all() and torch.isfinite(real_sham).all() and
             torch.isfinite(ratio).all() and ((real_auth!=0)|(real_sham==0)).all(),
             'e500-zero-dose-disagreement-or-nonfinite')
        zero+=int((real_auth==0).sum())
        ratios=ratio[real_auth>0].detach().cpu().tolist()
        case_ratios.extend(ratios)
        tensors=(authentic.delivered[key],sham.delivered[key],authentic.host_energy[key],sham.host_energy[key])
        amounts=torch.stack([t.sum() for t in tensors]).detach().cpu().tolist()
        need(all(isfinite(value) and value>=0 for value in amounts),'e500-finite-channel-energies')
        totals=channel_totals.setdefault(key[1],{name:[] for name in ENERGY_KEYS})
        for name,value in zip(ENERGY_KEYS,amounts,strict=True):
            totals[name].append(value)
    return {'blocks':len(case_ratios)+zero,'changed_blocks':len(case_ratios),'exact_zero_blocks':zero,
            'within_2pct':sum(x<=.02 for x in case_ratios),
            'max_relative_after_cast':max(case_ratios,default=0.),'max_relative_before_cast':jitter,
            'by_channel':{channel:{name:fsum(values) for name,values in energy.items()}
                          for channel,energy in channel_totals.items()}}


def merge_doses(parts):
    need(parts and all(r['blocks']==r['changed_blocks']+r['exact_zero_blocks']>0 and
                        0<=r['within_2pct']<=r['changed_blocks'] and r['exact_zero_blocks']>=0
                        for r in parts),'e500-dose-nonempty-summary')
    j=max(r['max_relative_before_cast'] for r in parts)
    x=max(r['max_relative_after_cast'] for r in parts)
    passed=sum(r['within_2pct'] for r in parts)
    n=sum(r['blocks'] for r in parts)
    changed=sum(r['changed_blocks'] for r in parts)
    energies={}
    for channel in ('k','v'):
        contributors=[r['by_channel'][channel] for r in parts if channel in r['by_channel']]
        if not contributors:
            continue
        need(all(set(r)==set(ENERGY_KEYS) and all(isfinite(v) and v>=0 for v in r.values())
                 for r in contributors),'e500-finite-channel-energies')
        amounts={key:fsum(item[key] for item in contributors) for key in ENERGY_KEYS}
        for role in ('authentic','sham'):
            host=amounts[f'{role}_host_sq']
            delta=amounts[f'{role}_delta_sq']
            amounts[f'{role}_displacement_over_host_frobenius']=sqrt(delta/host) if host else None
        energies[channel]=amounts
    need(energies,'e500-no-channel-energy-recorded')
    return {'blocks':n,'changed_blocks':changed,'exact_zero_blocks':n-changed,
            'within_2pct':passed,'max_relative_before_cast':j,
            'max_relative_after_cast':x,'technical_gate':j<=1e-12 and 100*passed>=99*changed and x<=.1,
            'by_channel':energies}


def logits_metrics(legacy_decoder,batch,logits):
    """E190 exact likelihood and word-argmax, plus a downstream target-vs-rival margin."""
    with torch.inference_mode():
        nll,pred=legacy_decoder.reduce(logits,batch.gold)
        z=logits.float()
        truth=z.gather(1,batch.gold[:,None]).squeeze(1)
        rival=z.scatter(1,batch.gold[:,None],float('-inf')).max(1).values
        margin=truth-rival
        ties=margin==0
    amounts=nll.detach().cpu().tolist()
    hits=(pred==batch.gold).detach().cpu().tolist()
    m=margin.detach().cpu().tolist()
    tie=ties.detach().cpu().tolist()
    results=[]
    start=0
    for count,context in zip(batch.counts,batch.contexts,strict=True):
        stop=start+count
        s=fsum(amounts[start:stop])
        ok=sum(hits[start:stop])
        need(s>=-1e-5,'e500-nonnegative-tied-probability-score')
        results.append({'word_nll':max(0.,s),'greedy_word':int(ok==count),'greedy_tokens':ok,
                        'context_tokens':context,'target_tokens':count,
                        'first_logit_margin':m[start],'first_top_tie':bool(tie[start]),
                        'any_gold_top_tie':any(tie[start:stop])})
        start=stop
    need(start==len(amounts)==len(m),'e500-complete-word-logit-map')
    return results
