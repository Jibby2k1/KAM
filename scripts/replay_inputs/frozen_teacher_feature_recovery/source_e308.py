"""Authenticate inherited source, assign exact primitive direction roles, and gate assessment."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import gcd
import re
from pathlib import Path

import numpy as np
import torch

from adaptive_readout import COEFFICIENT_PRIOR, ROLE_PARAMETERS, normalize
import run_e290 as e290
from source_e303 import authority as inherited_authority, known_prior, new_source as prior_source


HERE=Path(__file__).resolve().parent
LOCK='3f3790bd2c3c5ec9c98d4ef977a8d8fdbebbea749d482d5f8e4c8a68e46ba867'
TUPLES=np.array(list(product(range(9),repeat=4)),dtype=np.int64)
HEX=re.compile(r'[0-9a-f]{64}\Z')
MAPPED={'K4/pre32','K4/post4','T1/pre32','T1/post4','raw/raw4'}


def pinned(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def seed(domain,*fields):
    encoded='/'.join((domain,*map(str,fields))).encode('ascii')
    return int.from_bytes(sha256(encoded).digest()[:8],'big') & ((1<<63)-1)


def verify_stage():
    path=HERE/'LOCK_E308.json'
    e290.need(e290.digest(path)==LOCK,'E308 lock differs')
    cfg=e290.read(path)
    e290.need(e290.digest(HERE/'PROSPECTIVE_E308.md')==cfg['prospective_sha256'],'E308 prospective design differs')
    manifest=HERE/'E303_STAGE.sha256'
    e290.need(e290.digest(manifest)==cfg['e303_manifest_sha256'],'E303 inner source manifest differs')
    for row in manifest.read_text().splitlines():
        wanted,key=row.split(maxsplit=1)
        e290.need(e290.digest(HERE/key)==wanted,'E303 source member changed: '+key)
    c,p,canary,dev=inherited_authority()
    e290.need(cfg['prefix']['grid']==c['ridge_grid'] and cfg['prefix']['teacher_ridge']==c['base_lambda'] and
              cfg['physical_episode_batch']==p['batch_episodes']==12 and p['episode_length']==24 and
              ROLE_PARAMETERS['validation']==(.5,.25),'Inherited teacher, grid, or batch shape differs')
    receipts={}
    for key,value in cfg['e303_receipts'].items():
        path=HERE/'receipts_e303'/key
        e290.need(e290.digest(path)==value,'E303 safe receipt pin differs: '+key)
        receipts[key]=e290.read(path)
    a=receipts['aggregate.json']; r=receipts['endpoint-replay.json']
    e290.need(a['calibration_sha256']==cfg['e303_receipts']['calibration-seal.json'] and
              a['endpoint_replay_sha256']==cfg['e303_receipts']['endpoint-replay.json'] and
              a['e290_development_sha256']==c['e290_failed_development_sha256'] and
              a['e290_generated_canary_sha256']==c['e290_l4_canary_sha256'] and
              r['exact_final_development_endpoints_replayed']==20 and
              a['calibration_fixed_before_assessment'] is True and a['parameters_updated'] is False and
              a['e290_original_held_roles_opened'] is False and a['selected_lambdas']=={
                  'K4':'inf','T1':'inf','raw':'inf','teacher':'0.25'},'E303 result and exact premise differ')
    return cfg,c,p,canary,dev,receipts


def prior_custody(cfg,c,p,canary,receipts):
    seen=known_prior(p,canary)
    source=receipts['aggregate.json']['generated_source_custody']
    for domain in ('calibration','assessment'):
        seal=(HERE/'receipts_e303/calibration-seal.json',cfg['e303_receipts']['calibration-seal.json']) if domain=='assessment' else None
        *_,pin=prior_source(c,p,seen,domain,calibration_seal=seal)
        e290.need(pin==source['roles'][domain]['wire_commitment'],'E303 named role commitment differs')
    e290.need(seen.aggregate()==source,'E303 complete prior custody differs')
    return seen


def ray(scalars):
    centered=tuple(int(v)-4 for v in scalars)
    d=gcd(*(abs(v) for v in centered))
    return tuple(v//d for v in centered) if d else centered


def choose_bucket(cfg,key):
    component=','.join(map(str,key))
    return int.from_bytes(sha256(f"{cfg['direction_hash_domain']}/{component}".encode('ascii')).digest()[:8],'big')%100


def domain_geometry(cfg):
    roles={label:[] for label in cfg['role_edges']}
    direction_counts={label:set() for label in roles}
    for item in TUPLES:
        identity=ray(item)
        bucket=choose_bucket(cfg,identity)
        possible=[label for label,(left,right) in cfg['role_edges'].items() if left<=bucket<right]
        e290.need(len(possible)==1,'invalid direction bucket coverage')
        label=possible[0]
        roles[label].append(tuple(item))
        direction_counts[label].add(identity)
    records={label:np.asarray(values,dtype=np.int64,order='C') for label,values in roles.items()}
    summaries={label:{'primitive_signed_directions':len(direction_counts[label]),'ordered_scalar_tuples':len(values),
                      'bare_nine_token_rows':16*len(values),'tuples_sha256':sha256(values.astype('<i8').tobytes()).hexdigest(),
                      'role_admits_zero_scalar':bool(np.any(np.all(values==4,axis=1)))} for label,values in records.items()}
    return records,summaries


def teacher_vectors(source):
    scalar=(source[...,4:8].float()-6.)*.25
    signs=2*source[...,:4]-1
    pair=torch.stack((signs[...,0]*signs[...,1],signs[...,2]*signs[...,3]),dim=-1)
    signed=scalar*pair.repeat_interleave(2,dim=-1)
    return normalize(signed),normalize(scalar),scalar.ne(0).any(dim=-1,keepdim=True)


@dataclass(frozen=True)
class Role:
    name: str
    x: torch.Tensor
    y: torch.Tensor
    teacher: torch.Tensor
    raw: torch.Tensor
    nonzero: torch.Tensor
    pin: dict


def generated_role(cfg,tables,label,seen,*,release=None,expected=None):
    key='E308-'+label
    e290.need(label in cfg['roles'] and key not in seen.audit,'unregistered E308 domain')
    if label=='assessment':
        e290.need(release is not None and expected is not None and 'E308-fit' in seen.audit and 'E308-calibration' in seen.audit,
                  'E308 assessment needs completed fit and calibration authority')
        path,digest=release
        e290.need(e290.digest(path)==digest and e290.read(path)==expected and expected['study']==cfg['study'] and
                  expected['lock_sha256']==LOCK and expected['assessment_constructed'] is False and
                  expected['fit_tape']==seen.audit['E308-fit']['wire_commitment'] and
                  expected['calibration_tape']==seen.audit['E308-calibration']['wire_commitment'] and
                  expected['probe_optimizers_completed']==21 and len(expected['probe_picks'])==21 and
                  expected['source_direction_roles']==domain_geometry(cfg)[1] and
                  pinned(expected['endpoint_replay_sha256']) and pinned(expected['probe_common_order_sha256']) and
                  expected['probe_optimizer']==cfg['silu'] and len(expected['checkpoint_tensors_sha256'])==20 and
                  all(pinned(v) for v in expected['checkpoint_tensors_sha256'].values()) and
                  all(pinned(row['probe_selected_tensor_sha256']) and row['selected_family'] in ('affine','silu') and
                      row['silu_optimizer_steps']==cfg['silu']['updates'] and row['selected_affine_penalty'] in cfg['affine_ridge'] and
                      row['selected_silu_age'] in cfg['silu']['ages'] for row in expected['probe_picks'].values()) and
                  set(expected['prefix_regularizer_picks'])==MAPPED|{'teacher/oracle4','zero/zero4'} and
                  all(set(expected['prefix_regularizer_picks'][basis])=={'affine','silu','selected'} for basis in MAPPED) and
                  set(expected['prefix_regularizer_picks']['teacher/oracle4'])=={'oracle'} and
                  set(expected['prefix_regularizer_picks']['zero/zero4'])=={'zero'} and
                  all(value in cfg['prefix']['grid'] for basis in expected['prefix_regularizer_picks'].values() for value in basis.values()),
                  'E308 assessment authority does not bind exact calibration choices')
    else:
        e290.need(release is None and expected is None and 'E308-assessment' not in seen.audit and
                  (label=='fit' or 'E308-fit' in seen.audit),'E308 role order differs from registration')
    role=cfg['roles'][label]
    n=role['episodes']
    generator=lambda kind:torch.Generator(device='cpu').manual_seed(seed('kam-e308-source-v1',role['domain'],role['seed'],kind))
    coord=torch.as_tensor(tables[label],dtype=torch.long)
    chosen=coord[torch.randint(len(coord),(n,24),generator=generator('scalar'))]
    cues=torch.randint(2,(n,24,4),generator=generator('cue'))
    read=torch.full((n,24,1),11,dtype=torch.long)
    x=torch.cat((cues,chosen+2,read),dim=-1)
    teacher,raw,nonzero=teacher_vectors(x)
    coef=torch.tensor(COEFFICIENT_PRIOR,dtype=torch.float32)+.5*torch.randn(n,4,generator=generator('coefficients'))
    y=(teacher*coef[:,None,:]).sum(-1)+.25*torch.randn(n,24,generator=generator('noise'))
    e290.need(x.shape==(n,24,9) and y.shape==(n,24) and y.dtype==torch.float32 and torch.isfinite(y).all(),
              'unexpected E308 source types or geometry')
    pin=e290.info_pin(x,y)
    result=seen.admit(key,x,y,pin,new=False)
    e290.need(result['complete_row_overlap_with_prior_roles']==0,'E308 complete supervised observation intersects earlier role')
    return Role(label,x,y,teacher,raw,nonzero,pin)
