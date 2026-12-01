#!/usr/bin/env python3
"""Public source feasibility and CPU invariants for the native support intervention."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from kam.memory.gates import ZeroInitGate
from kam.memory.sparse_kam import SparseMemoryConfig, SparseSeparableMemory
from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder

PROTOCOL = 'kam-ld06-public-natural-donor-feasibility-v1'
SOURCE_SHA256 = '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
SOURCE_COMMIT = '311a76505de86fb5a254084389d6331da846fe7c'
SOURCE_BLOB = '7dcb3a2d4cc3b48b6283dd46870bfeb78f88aac9'
SPLITS = ('fit','development','test')
WIDTH, MODEL_DIM, SUPPORTS, TOP, POSITION_BAND = 128, 48, 64, 4, 16
HASH_SEED = 119207
DONOR_SEED = 119213
HEADERS = re.compile(rb"(?:\A|\n\n)([A-Za-z][A-Za-z0-9 .'\-]{1,48}):\r?\n")
PLAY_MARKERS = re.compile(rb'(?im)^\s*(?:act|scene)\s+[IVXLCDM0-9.]{1,6}(?:\.|\s*$)')


def digest(payload):
    return sha256(payload).hexdigest()


def shuffle_key(*fields):
    return sha256(':'.join(map(str,fields)).encode()).digest()


@dataclass(frozen=True)
class Speech:
    speaker: bytes
    start: int
    stop: int


def source_documents(payload):
    headings = tuple(HEADERS.finditer(payload))
    if not headings or headings[0].start()!=0:
        raise ValueError('expected a complete speech header at the source start')
    documents = []
    for index,head in enumerate(headings):
        start = head.end()
        end = headings[index+1].start() if index+1<len(headings) else len(payload)
        name = b' '.join(head[1].lower().split())
        if start < end:
            documents.append(Speech(name,start,end))
    assert all(old.stop < new.start for old,new in zip(documents,documents[1:]))
    return documents


def split_docs(payload):
    sections = {name:[] for name in SPLITS}
    documents = source_documents(payload)
    # The original 90/5/5 language splits held out the final ten percent.
    source_limit = 9*len(payload)//10
    for doc in documents:
        if doc.stop > source_limit or doc.stop-doc.start < WIDTH+1:
            continue
        key = int.from_bytes(shuffle_key(PROTOCOL,HASH_SEED,doc.speaker)[:8],'little') % 100
        split = 'fit' if key<70 else 'development' if key<85 else 'test'
        sections[split].append(doc)
    groups = {name:{doc.speaker for doc in rows} for name,rows in sections.items()}
    assert sum(map(len,groups.values()))==len(set().union(*groups.values()))
    return documents,sections,groups,source_limit


def lock_panel(payload, docs, source_texts, name, *, return_speakers=False):
    seen = set()
    tokens, identities, offsets, rejections = [], [], [], Counter()
    for doc in docs:
        block = payload[doc.start:doc.stop]
        room = len(block)-WIDTH
        step = int.from_bytes(shuffle_key(HASH_SEED,name,doc.start)[:8],'little') % room
        contents = block[step:step+WIDTH+1]
        if contents in seen or any(contents in other for other in source_texts.values()):
            rejections['duplicate_exact_129_bytes'] += 1
            continue
        seen.add(contents)
        offsets.append((doc.start,doc.stop,step))
        identities.append(digest(doc.speaker))
        tokens.append(np.frombuffer(contents,dtype=np.uint8))
    panel = np.stack(tokens)
    seal = {'complete_speech_windows':len(panel),'total_next_byte_labels':len(panel)*WIDTH,
            'distinct_speakers':len(set(identities)),'rejections':dict(rejections),
            'ordered_129_byte_sha256':digest(panel.tobytes()),
            'speech_intervals_sha256':digest(np.asarray(offsets,dtype='<i8').tobytes())}
    if return_speakers:
        return panel, seal, identities
    return panel, seal


def donor_indices(current,positions,documents,seed):
    buckets = defaultdict(list)
    for i,(byte,pos) in enumerate(zip(current,positions,strict=True)):
        buckets[int(byte),int(pos)//POSITION_BAND].append(i)
    result = np.arange(len(current),dtype=np.int64)
    eligible = np.zeros(len(result),dtype=bool)
    for bucket in buckets.values():
        by_doc = defaultdict(list)
        for index in bucket:
            by_doc[int(documents[index])].append(index)
        if len(by_doc)<2:
            continue
        order = {doc:sorted(rows,key=lambda index:shuffle_key(seed,index)) for doc,rows in by_doc.items()}
        dominant = min(order,key=lambda doc:(-len(order[doc]),doc))
        other_count = len(bucket)-len(order[dominant])
        if len(order[dominant])>other_count:
            order[dominant] = order[dominant][:other_count]
        grouped = [i for doc in sorted(order) for i in order[doc]]
        largest = max(map(len,order.values()))
        assert 2*largest <= len(grouped)
        result[grouped] = grouped[largest:]+grouped[:largest]
        eligible[grouped] = True
    assigned = result[eligible]
    assert sorted(assigned.tolist()) == np.flatnonzero(eligible).tolist()
    assert np.all(documents[eligible] != documents[assigned])
    assert np.array_equal(current[eligible],current[assigned])
    assert np.array_equal(positions[eligible]//POSITION_BAND,positions[assigned]//POSITION_BAND)
    return result,eligible,buckets


def source_report(path):
    payload = path.read_bytes()
    assert digest(payload)==SOURCE_SHA256
    all_speeches,sections,groups,limit = split_docs(payload)
    joined = {name:b'\x00'.join(payload[doc.start:doc.stop] for doc in docs) for name,docs in sections.items()}
    receipt = {}
    for name, docs in sections.items():
        material, seal = lock_panel(payload,docs,{k:v for k,v in joined.items() if k!=name},name)
        if name!='fit':
            c = material[:,:-1].ravel()
            pos = np.tile(np.arange(WIDTH),len(material))
            doc = np.repeat(np.arange(len(material)),WIDTH)
            result,mask,buckets = donor_indices(c,pos,doc,DONOR_SEED)
            shares = mask.reshape(-1,WIDTH).mean(1)
            seal.update({'same_byte_position_band_donor_coverage':float(mask.mean()),
                         'complete_windows_with_80pc_or_more_donors':int((shares>=.8).sum()),
                         'nonempty_current_byte_position_buckets':len(buckets),
                         'conditional_donor_sha256':digest(result.astype('<i8').tobytes()+mask.tobytes())})
        receipt[name] = {'registered_speakers':len(groups[name]),'eligible_raw_bytes':len(joined[name])+1-len(docs),**seal}
    return {'corpus_sha256':SOURCE_SHA256,'corpus_git_blob':SOURCE_BLOB,'source_revision':SOURCE_COMMIT,
            'source_bytes':len(payload),'source_speeches':len(all_speeches),'explicit_act_or_scene_markers':len(PLAY_MARKERS.findall(payload)),
            'historical_tail_reserved_from_byte':limit,'split_group':'complete speaker group, with full speech as a document',
            'fold_percent':[70,15,15], 'windows_are_disjoint_from_all_other_fold_text_by_exact_search':True,
            'scope_limit':'The versioned source has no detected act/scene IDs. Speech documents and speakers are isolated, with no inferred play-level holdout.',
            'panels':receipt}


class LocalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(MODEL_DIM,SUPPORTS,bias=False)
        self.down = nn.Linear(SUPPORTS,MODEL_DIM,bias=False)
        self.gate = ZeroInitGate()

    def forward(self, x):
        return self.gate(self.down(F.silu(self.up(x))))


def capacity_matched(*, key_seed=119221):
    bank = SparseSeparableMemory(SparseMemoryConfig(d_model=MODEL_DIM,num_supports=SUPPORTS,top_k=TOP,
                                                   geometry_mode='learned_full',include_global=False),seed=key_seed)
    mlp = LocalMLP()
    count = lambda module:sum(p.numel() for p in module.parameters() if p.requires_grad)
    params = 2 * MODEL_DIM * SUPPORTS + 1
    assert count(bank)==count(mlp)==params
    return bank,mlp,params


def read_bank(idx, weights, values, gate):
    return gate((weights.unsqueeze(-1)*values[idx]).sum(1))


def angle_control(native, alternative, rng):
    """Rescale the wrong read and give an ambient control the same norm and chord length."""
    length = native.norm(dim=1,keepdim=True)
    other = alternative.norm(dim=1,keepdim=True)
    good = (length>1.e-12) & (other>1.e-12) & (alternative!=native).any(dim=1,keepdim=True)
    a = native / length.clamp_min(1.e-12)
    b = alternative / other.clamp_min(1.e-12)
    wrong_scaled = torch.where(good,length*b,native)
    chord = (a-b).norm(dim=1,keepdim=True)
    # The chord and the half-product remain accurate near parallel and antipodal reads.
    sine = .5*chord*(a+b).norm(dim=1,keepdim=True)
    axial_change = -.5*chord.square()*a
    noise = torch.randn(native.shape,device=native.device,dtype=native.dtype,generator=rng)
    orthogonal = noise-(noise*a).sum(dim=1,keepdim=True)*a
    unit = F.normalize(orthogonal,dim=1)
    ambient = torch.where(good,native+length*(axial_change+sine*unit),native)
    torch.testing.assert_close(wrong_scaled.norm(dim=1),length[:,0],rtol=1.e-12,atol=1.e-12)
    torch.testing.assert_close(ambient.norm(dim=1),length[:,0],rtol=1.e-12,atol=1.e-12)
    a_change,b_change = (wrong_scaled-native).norm(dim=1), (ambient-native).norm(dim=1)
    torch.testing.assert_close(a_change,b_change,rtol=1.e-10,atol=1.e-12)
    return wrong_scaled,ambient,good[:,0] & (a_change>1.e-12)


@torch.inference_mode()
def fixture():
    torch.set_num_threads(1)
    torch.manual_seed(119223)
    bank,mlp,params = capacity_matched()
    bank,mlp = bank.double(),mlp.double()
    docs = np.repeat(np.arange(5),WIDTH)
    positions = np.tile(np.arange(WIDTH),5)
    current = np.tile(np.arange(WIDTH)%4,5)
    # A deliberately singleton category tests the untouched unmatched path.
    current[0] = 70
    mapped, eligible, boxes = donor_indices(current,positions,docs,DONOR_SEED)
    again, repeated, _ = donor_indices(current,positions,docs,DONOR_SEED)
    assert np.array_equal(mapped,again) and np.array_equal(eligible,repeated)
    assert not eligible[0] and mapped[0]==0
    dominant_docs = np.array([0]*7+[1]*2+[2])
    pruned, keep, _ = donor_indices(np.zeros(10),np.zeros(10),dominant_docs,DONOR_SEED)
    assert int(keep.sum())==6 and int(keep[:7].sum())==3
    assert np.all(dominant_docs[keep] != dominant_docs[pruned[keep]])
    assert sorted(pruned[keep].tolist())==np.flatnonzero(keep).tolist()
    x = torch.randn(len(docs),MODEL_DIM,dtype=torch.double)
    route = bank.route(x,return_diagnostics=False)
    gate_zero = bank(x)
    assert not bool(gate_zero.any()) and not bool(mlp(x).any())
    copy = x+gate_zero
    assert torch.equal(copy,x)
    initial_native = read_bank(route.indices,route.weights,bank.experts.values,bank.gate)
    zero_donor = read_bank(route.indices[mapped],route.weights,bank.experts.values,bank.gate)
    assert torch.equal(initial_native,zero_donor) and not bool(zero_donor.any())
    bank.gate.logit.fill_(.7)
    native = bank(x)
    active = read_bank(route.indices,route.weights,bank.experts.values,bank.gate)
    assert torch.equal(native,active)
    unchanged = angle_control(native,native,torch.Generator().manual_seed(119229))
    assert torch.equal(unchanged[0],native) and torch.equal(unchanged[1],native) and not bool(unchanged[2].any())
    raw_donor = read_bank(route.indices[mapped],route.weights,bank.experts.values,bank.gate)
    wrong,ambient,live = angle_control(native,raw_donor,torch.Generator().manual_seed(119229))
    assert not bool(live[~eligible].any()) and bool(live[eligible].any())
    indices = route.indices.numpy()
    for each in boxes.values():
        rows = np.asarray(each,dtype=np.int64)
        assert np.array_equal(np.sort(indices[rows],axis=0),np.sort(indices[mapped[rows]],axis=0))
    pi = (torch.arange(SUPPORTS)+19)%SUPPORTS
    relabeled = torch.empty_like(bank.experts.values)
    relabeled[pi] = bank.experts.values
    assert torch.equal(native,read_bank(pi[route.indices],route.weights,relabeled,bank.gate))
    reference = torch.zeros((4,MODEL_DIM),dtype=torch.float64)
    reference[:,0] = 1.
    near = reference.clone()
    near[0,1] = 1.e-10
    near[1,0] = -1.
    near[1,1] = 1.e-10
    near[2,0] = 2.
    near[3,0] = -1.
    near_match,near_control,near_live = angle_control(reference,near,torch.Generator().manual_seed(119231))
    assert near_live.tolist()==[True,True,False,True]
    torch.testing.assert_close((near_match-reference).norm(dim=1),(near_control-reference).norm(dim=1),rtol=1.e-10,atol=1.e-12)
    reroute = route.indices[mapped]
    return {'exact_matched_trainable_parameters':params,'controls':['zero gate','unchanged route','paired identity relabel'],
            'deterministic_donor_index_replay':True,'group_block_diameter_and_wrap_capacity_checked':True,'top_four_rank_histograms_exact_within_buckets':True,
            'tokens_with_different_ordered_route':int((reroute!=route.indices).any(dim=1).sum()),
            'equal_native_donor_ambient_residual_norms':True,'equal_ambient_and_donor_displacements':True,'near_parallel_and_antipodal_chords_verified':True,
            'maximum_absolute_chord_error':float(((wrong-native).norm(dim=1)-(ambient-native).norm(dim=1)).abs().max())}



def frozen_decoder_fixture():
    torch.manual_seed(119233)
    base = ModernDecoder(TransformerConfig(d_model=MODEL_DIM,n_heads=4,n_layers=1,d_ff=96,
                                          vocab_size=256,max_seq_len=WIDTH)).requires_grad_(False).eval()
    synthetic = torch.randint(0,256,(2,WIDTH+1))
    capture = []
    handle = base.final_norm.register_forward_pre_hook(lambda _mod, args:capture.append(args[0].detach()))
    try:
        before = base(synthetic[:,:-1])
    finally:
        handle.remove()
    hidden, = capture
    params_before = [p.detach().clone() for p in base.parameters()]
    bank,mlp,params = capacity_matched()
    fitted = {}
    for name,branch in (('top_four',bank),('local_mlp',mlp)):
        optimizer = torch.optim.AdamW(branch.parameters(),lr=1.e-3,weight_decay=.01)
        assert torch.equal(base.lm_head(base.final_norm(hidden+branch(hidden))),before)
        for update in range(2):
            optimizer.zero_grad(set_to_none=True)
            logits = base.lm_head(base.final_norm(hidden+branch(hidden)))
            loss = F.cross_entropy(logits.flatten(0,1),synthetic[:,1:].flatten())
            loss.backward()
            if update == 0:
                assert all(not bool(p.grad.any()) for p in branch.parameters()
                           if p is not branch.gate.logit and p.grad is not None)
            optimizer.step()
        assert abs(float(branch.gate.scale.detach()))>0 and torch.isfinite(loss)
        fitted[name] = {'two_finite_updates':True,'opened_gate':True}
    assert all(p.grad is None and torch.equal(p,old) for p,old in zip(base.parameters(),params_before,strict=True))
    return {'synthetic_decoder_updates':fitted,'common_backbone_frozen':True,'identical_initial_logits':True,
            'branch_parameter_count':params,'frozen_backbone_parameter_count':sum(p.numel() for p in base.parameters())}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    start = perf_counter()
    outcome = {'protocol':PROTOCOL,'purpose':'data feasibility and algebraic CPU controls, without model training or scores',
               'source':source_report(a.source),'fixture':fixture() | frozen_decoder_fixture(),
               'code_sha256':digest(Path(__file__).read_bytes())}
    outcome['wall_seconds'] = perf_counter()-start
    a.output.write_text(json.dumps(outcome,sort_keys=True,indent=2)+'\n')
