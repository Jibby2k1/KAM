"""Complete post-attention residual capture and replay in a stock HF decoder."""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass

import torch
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from pinned_e500_patch import Coordinates, ProjectionCapture, bits, need


CELLS = {'00': None, '10': 'k', '01': 'v', '11': 'kv'}


@dataclass(frozen=True)
class Geometry:
    host: torch.Tensor
    alternate: torch.Tensor
    valid: torch.Tensor
    live: torch.Tensor
    selected: torch.Tensor
    guards: torch.Tensor
    attention: torch.Tensor
    positions: torch.Tensor
    query_positions: torch.Tensor
    target: torch.Tensor

    def validate(self):
        b, w = self.host.shape
        ids = (self.host, self.alternate, self.positions)
        need(all(t.shape == (b, w) and t.device == self.host.device and t.dtype == torch.long for t in ids)
             and all(t.shape == (b, w) and t.device == self.host.device and t.dtype == torch.bool for t in
                     (self.valid, self.live, self.selected, self.guards)), 'e517-fixed-physical-shapes')
        protected = self.coordinates()
        row = torch.arange(b, device=self.host.device)
        need(self.query_positions.shape == self.target.shape == (b,) and self.query_positions.dtype == self.target.dtype == torch.long
             and (self.host[~self.selected]==self.alternate[~self.selected]).all()
             and (self.host[self.selected]!=self.alternate[self.selected]).all()
             and self.valid[row,self.query_positions].all()
             and (protected.padded < self.query_positions[:,None]).all(), 'e517-exact-six-old-carrier-differences')
        axes = torch.arange(w, device=self.host.device)
        expected = (axes[:,None]>=axes[None,:])[None,None,:,:] & self.live[:,None,None,:]
        need(self.attention.is_contiguous() and bits(self.attention,expected)
             and not (self.live&~self.valid).any(), 'e517-exact-fixed-causal-attention-support')

    def coordinates(self):
        return Coordinates.from_geometry(self.selected,self.live,self.guards,self.valid)


def same(a,b,tag):
    need(bits(a,b) and a.stride()==b.stride(),tag)


def retained(value):
    return value.detach().clone(memory_format=torch.preserve_format)


class CutTrace:
    def __init__(self, block, next_block, geometry, replacement=None, *, unsafe_norm_only=False):
        self.block = block
        self.next_block = next_block
        self.geometry = geometry
        self.replacement = replacement
        self.unsafe_norm_only = unsafe_norm_only
        self.captures = {}
        self.calls = {}
        self.rebuilding = False

    def record(self,key,tensor):
        need(isinstance(tensor,torch.Tensor) and key not in self.captures,'e517-complete-exact-once-cut-trace')
        self.captures[key]=retained(tensor)

    def geometry_at(self,kwargs):
        same(kwargs['position_ids'],self.geometry.positions,'e517-native-absolute-rotary-positions')
        same(kwargs['attention_mask'],self.geometry.attention,'e517-native-causal-mask-bits')
        need(kwargs.get('past_key_values') is None and kwargs.get('use_cache') is False,
             'e517-cache-free-independent-complete-residual')
        cos,sin=kwargs['position_embeddings']
        self.record('cos',cos)
        self.record('sin',sin)

    def before_block(self,_block,args,kwargs):
        self.geometry_at(kwargs)
        self.record('ingress',args[0])

    def before_attention(self,_attn,_args,kwargs):
        self.record('incoming_query_state',kwargs['hidden_states'])
        same(kwargs['attention_mask'],self.geometry.attention,'e517-stock-attention-native-mask')
        same(kwargs['position_ids'],self.geometry.positions,'e517-stock-attention-native-rotary-positions')
        for label,tensor in zip(('cos','sin'),kwargs['position_embeddings'],strict=True):
            same(tensor,self.captures[label],'e517-fixed-native-attention-RoPE')

    def before_mlp_norm(self,_norm,args):
        self.calls['norm']=self.calls.get('norm',0)+1
        if self.rebuilding:
            same(args[0],self.replacement,'e517-full-supplied-state-uses-MLP-path')
            return None
        self.record('cut',args[0])
        if self.unsafe_norm_only:
            return (self.replacement,)
        return None

    def ending_block(self,_block,_args,output):
        self.record('stock_exit',output)
        if self.replacement is None or self.unsafe_norm_only:
            self.record('exit',output)
            return None
        x=self.replacement
        cut=self.captures['cut']
        need(type(x) is torch.Tensor and x.shape==cut.shape and x.stride()==cut.stride()
             and x.dtype==cut.dtype==torch.bfloat16 and x.device==cut.device
             and torch.isfinite(x).all(),'e517-complete-native-cut-replacement')
        self.rebuilding=True
        try:
            result=x+self.block.mlp(self.block.post_attention_layernorm(x))
        finally:
            self.rebuilding=False
        self.record('exit',result)
        return result

    def following_layer(self,_block,args,kwargs):
        self.record('next_ingress',args[0])
        same(kwargs['attention_mask'],self.geometry.attention,'e517-continuation-mask-fixed')
        same(kwargs['position_ids'],self.geometry.positions,'e517-continuation-positions-fixed')
        need(kwargs.get('past_key_values') is None and kwargs.get('use_cache') is False,
             'e517-continuation-cache-free')
        for label,tensor in zip(('cos','sin'),kwargs['position_embeddings'],strict=True):
            same(tensor,self.captures[label],'e517-continuation-RoPE-fixed')

    @contextmanager
    def installed(self):
        with ExitStack() as hooks:
            hooks.callback(self.block.register_forward_pre_hook(self.before_block,with_kwargs=True).remove)
            hooks.callback(self.block.self_attn.register_forward_pre_hook(self.before_attention,with_kwargs=True).remove)
            hooks.callback(self.block.post_attention_layernorm.register_forward_pre_hook(self.before_mlp_norm).remove)
            hooks.callback(self.block.register_forward_hook(self.ending_block).remove)
            hooks.callback(self.next_block.register_forward_pre_hook(self.following_layer,with_kwargs=True).remove)
            yield self
        expected={'ingress','incoming_query_state','cos','sin','cut','stock_exit','exit','next_ingress'}
        need(set(self.captures)==expected and self.calls=={'norm':2 if self.replacement is not None
             and not self.unsafe_norm_only else 1},'e517-complete-block-cut-and-recontinuation-coverage')
        same(self.captures['exit'],self.captures['next_ingress'],'e517-complete-block-output-entered-stock-next-layer')


def generated_llama_contract(model,layer):
    layers=model.model.layers
    need(model.config.model_type=='llama' and model.config._attn_implementation=='sdpa'
         and len(layers)==3 and layer==1 and type(layers[layer]) is LlamaDecoderLayer
         and type(layers[layer+1]) is LlamaDecoderLayer and not model.training
         and model.dtype==torch.bfloat16 and all(not m._forward_hooks and not m._forward_pre_hooks
                                                 for m in model.modules()),
         'e517-three-layer-untouched-generated-llama-BF16-SDPA')


def forward(model,geo,ids,layer,*,cut=False,channel=None,donor=None,replacement=None,unsafe=False):
    block=model.model.layers[layer]
    trace=CutTrace(block,model.model.layers[layer+1],geo,replacement,unsafe_norm_only=unsafe) if cut else None
    action=('authentic' if channel is not None else 'capture')
    observing=cut and replacement is None
    need(isinstance(ids,torch.Tensor) and ids.shape==geo.host.shape and ids.device==geo.host.device and
         (not unsafe or replacement is not None) and (replacement is None or cut and channel is None),
         'e517-separated-activation-replay-and-projection-edits')
    patch=ProjectionCapture(model,(layer,),geo.coordinates(),action=action,channels=channel or 'kv',
                            donor=donor,shadow=observing) if channel is not None or observing else None
    with torch.inference_mode(), trace.installed() if trace else nullcontext(), patch or nullcontext():
        native=model(input_ids=ids,attention_mask=geo.attention,position_ids=geo.positions,use_cache=False)
    result=native.logits
    need(native.past_key_values is None and result.dtype==torch.bfloat16 and result.shape[:2]==ids.shape
         and torch.isfinite(result).all(),'e517-native-complete-head-logits')
    return result,trace,patch


def receive_donor(model,geometry,ids,layer):
    coords=geometry.coordinates()
    with torch.inference_mode(), ProjectionCapture(model,(layer,),coords,action='capture') as capture:
        model(input_ids=ids,attention_mask=geometry.attention,position_ids=geometry.positions,use_cache=False)
    return capture.payload


def four_cells(model,geo,ids,donor_ids,layer):
    """Check all three replay tracks and paired factor isolation on the unchanged host."""
    geo.validate()
    generated_llama_contract(model,layer)
    donor=receive_donor(model,geo,donor_ids,layer)
    native={cell:forward(model,geo,ids,layer,channel=channel,donor=donor if channel else None)[0]
            for cell,channel in CELLS.items()}
    traces={}
    projections={}
    states={}
    for cell,channel in CELLS.items():
        logits,trace,patch=forward(model,geo,ids,layer,cut=True,channel=channel,donor=donor if channel else None)
        same(logits,native[cell],'e517-cut-observation-does-not-change-original-cell')
        states[cell]=trace.captures['cut']
        traces[cell]=trace.captures
        projections[cell]=patch.full

    for cell,channel in CELLS.items():
        trace=traces[cell]
        base=traces['00']
        for name in ('ingress','incoming_query_state','sin','cos'):
            same(trace[name],base[name],'e517-unchanged-incoming-state-and-RoPE')
        actual=projections[cell]
        for component in ('q','k','v'):
            inlet=actual[(layer,component,'in')]
            outlet=actual.get((layer,component,'out'),inlet)
            same(inlet,projections['00'][(layer,component,'in')],'e517-fixed-projected-QKV-before-edits')
            if channel is not None and component in channel:
                need(bits(outlet[~geo.selected],inlet[~geo.selected])
                     and bits(outlet[geo.selected].reshape(donor[layer,component].shape),donor[layer,component]),
                     'e517-exact-coherent-disjoint-KV-donor-copies')
            else:
                same(outlet,inlet,'e517-only-designated-immediate-channels-change')

        replayed,replay,_=forward(model,geo,ids,layer,cut=True,replacement=states[cell])
        same(replay.captures['cut'],states['00'],'e517-replacement-prefix-always-native-unedited-host')
        same(replay.captures['exit'],trace['stock_exit'],'e517-complete-residual-replay-exact-block-output')
        same(replayed,native[cell],'e517-complete-residual-replay-exact-terminal-logits')

    native_repeat,_,_=forward(model,geo,ids,layer)
    same(native_repeat,native['00'],'e517-repeat-unedited-baseline-bitwise')
    broken,unsafe,_=forward(model,geo,ids,layer,cut=True,replacement=states['11'],unsafe=True)
    need(not bits(unsafe.captures['exit'],traces['11']['exit']) and not bits(broken,native['11']),
         'e517-norm-only-injection-negative-actually-fails')
    generated_llama_contract(model,layer)
    return states,native
