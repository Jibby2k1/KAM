"""Exact paired generated source for the contextual-bank factorial."""
from collections import Counter
from hashlib import sha256

import numpy as np


ALIASES=32
BITS=44
RECORD=46
TASK_EQUAL=47
TASK_FIRST=48
READ=49
MASK=50


def rng(seed,stage,width):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([301239,seed,stage,width])))


def roster(increments):
    return np.array([(a,(a+increment)%12) for increment in increments for a in range(12)],dtype=np.uint8)


def fit_pairs(p,seed):
    d=p['data']
    stream=rng(d['fit_seed'],seed,48)
    base=roster(d['train_increments'])
    epoch=np.repeat(base,2,axis=0)
    groups=d['groups_per_update']*p['updates']
    n,tail=divmod(groups,len(epoch))
    assert tail==len(base)+4
    extra=np.array([(i,i+1) for i in range(4)],dtype=np.uint8)
    seq=np.concatenate([*(stream.permutation(epoch) for _ in range(n)),stream.permutation(np.concatenate((base,extra)))])
    return seq


def panel_pairs(p,role,width):
    d=p['data']
    if role=='dev':
        base=roster(d['dev_increments']); seed=d['dev_seed']; repeats=d['dev_repeats_per_pair']
    elif role=='held_novel':
        base=roster(d['held_increments']); seed=d['held_novel_seed']; repeats=d['held_novel_repeats_per_pair']
    elif role=='held_familiar':
        base=roster(d['train_increments']); seed=d['held_familiar_seed']; repeats=d['held_familiar_repeats_per_pair']
    elif role=='canary':
        base=roster(d['train_increments']); seed=d['canary_seed']; repeats=1
    else:
        raise ValueError('unknown panel role')
    return rng(seed,311,width).permutation(np.repeat(base,repeats,axis=0)),seed


def materialize(p,pairs,seed,phase,width):
    """Eight related rows for every ordered alias request, with fresh unrelated records."""
    g=len(pairs)
    stream=rng(seed,phase,width)
    starts=np.array(p['data']['record_starts'][str(width)],dtype=np.int64)
    # Shuffle the ten non-target names, then choose four, and shuffle the six live records.
    scores=stream.random((g,12))
    scores[np.arange(g)[:,None],pairs]=2.
    unrelated=np.argsort(scores,axis=1,kind='stable')[:,:4]
    names=np.concatenate((pairs,unrelated),axis=1)
    names=np.take_along_axis(names,np.argsort(stream.random((g,6)),axis=1,kind='stable'),axis=1)
    base=stream.integers(0,32,size=(g,width),dtype=np.uint8)
    base[:,starts]=RECORD
    base[:,starts+1]=names+ALIASES
    base[:,starts+2]=stream.integers(0,2,size=(g,6),dtype=np.uint8)+BITS
    base[:,-4]=TASK_EQUAL
    base[:,-3:-1]=pairs+ALIASES
    base[:,-1]=READ
    x=np.repeat(base[:,None,:],8,axis=1)
    x[:,4:,-4]=TASK_FIRST
    pos_first=starts[np.argmax(names==pairs[:,0,None],axis=1)]+2
    pos_second=starts[np.argmax(names==pairs[:,1,None],axis=1)]+2
    a=np.array([0,0,1,1,0,0,1,1],dtype=np.uint8)
    b=np.array([0,1,0,1,0,1,0,1],dtype=np.uint8)
    x[np.arange(g)[:,None],np.arange(8),pos_first[:,None]]=BITS+a
    x[np.arange(g)[:,None],np.arange(8),pos_second[:,None]]=BITS+b
    y=np.broadcast_to(np.concatenate(((a[:4]==b[:4]).astype(np.uint8),a[4:])),(g,8)).copy()
    return np.ascontiguousarray(x),np.ascontiguousarray(y)


def fit(p,seed):
    d=p['data']; pairs=fit_pairs(p,seed)
    return materialize(p,pairs,d['fit_seed'],seed+600,d['fit_width'])


def panel(p,role,width):
    pairs,seed=panel_pairs(p,role,width)
    return materialize(p,pairs,seed,719,width)


def parse(x,y):
    """Independently parse literal marker, record, suffix and answer identities."""
    g,rows,width=x.shape
    if rows!=8 or y.shape!=(g,8) or not np.all(x[:,:,-1]==READ):
        raise ValueError('incomplete eight-row source group')
    flat=x.reshape(-1,width)
    nt=len(flat)
    numbers,positions=np.where(flat==RECORD)
    if not np.array_equal(numbers,np.repeat(np.arange(nt),6)):
        raise ValueError('invalid literal record count')
    positions=positions.reshape(nt,6)
    if not np.all(np.diff(positions,axis=1)>2) or np.any(positions+2>=width-4):
        raise ValueError('record/query position overlap')
    visible=np.ones_like(flat,dtype=bool)
    visible[:,-4:]=False
    visible[np.arange(nt)[:,None],(positions[:,:,None]+np.arange(3)).reshape(nt,18)]=False
    if np.any(flat[visible]>=32):
        raise ValueError('operation or record token present in filler')
    names=flat[np.arange(nt)[:,None],positions+1]
    values=flat[np.arange(nt)[:,None],positions+2]
    if not np.all((names>=ALIASES)&(names<ALIASES+12)) or not np.all(np.diff(np.sort(names,axis=1),axis=1)>0):
        raise ValueError('record aliases are not distinct in the original domain')
    if not np.all((values==BITS)|(values==BITS+1)):
        raise ValueError('invalid literal record values')
    first_mask=names==flat[:,-3,None]
    second_mask=names==flat[:,-2,None]
    if not np.all(first_mask.sum(1)==1) or not np.all(second_mask.sum(1)==1) or np.any(first_mask&second_mask):
        raise ValueError('independent query address resolution failed')
    i,j=(positions[np.arange(nt),bound.argmax(1)]+2 for bound in (first_mask,second_mask))
    first=flat[np.arange(nt),i]-BITS
    second=flat[np.arange(nt),j]-BITS
    eq=flat[:,-4]==TASK_EQUAL
    if not np.array_equal(eq.reshape(g,8),np.broadcast_to([1,1,1,1,0,0,0,0],(g,8))) or np.any(flat[~eq,-4]!=TASK_FIRST):
        raise ValueError('task orientation differs from the source contract')
    if not np.array_equal(first.reshape(g,8),np.broadcast_to([0,0,1,1,0,0,1,1],(g,8))) or not np.array_equal(second.reshape(g,8),np.broadcast_to([0,1,0,1,0,1,0,1],(g,8))):
        raise ValueError('signed quartet is incomplete')
    if not np.array_equal(np.where(eq,first==second,first).reshape(g,8),y):
        raise ValueError('source labels do not agree with independent parser')
    stripped=flat.copy()
    stripped[np.arange(nt),i]=MASK
    stripped[np.arange(nt),j]=MASK
    stripped[:,-4]=0
    stripped=stripped.reshape(g,8,width)
    if not np.all(stripped==stripped[:,0:1,:]):
        raise ValueError('group has multiple underlying source contexts')
    sham=np.abs((positions+2)-i[:,None]).astype(np.int64)
    sham[first_mask|second_mask]=width+1
    sham_position=positions[np.arange(nt),np.argmin(sham,axis=1)]+2
    return i.reshape(g,8),j.reshape(g,8),sham_position.reshape(g,8)


def modify(x,y,mode):
    if mode=='full':
        return x
    out=x.copy()
    if mode=='query_only':
        out[:,:,:-4]=MASK
        return out
    first,_,sham=parse(x,y)
    if mode not in ('target','sham'):
        raise ValueError('unknown key mask')
    slots=first if mode=='target' else sham
    out[np.arange(len(out))[:,None],np.arange(8),slots]=MASK
    return out


def panel_pin(x,y):
    h=sha256(f'{x.shape}|{y.shape}|u1'.encode())
    h.update(x.tobytes()); h.update(y.tobytes())
    return h.hexdigest()


def source_info(x,y,allowed,registry):
    first,_,sham=parse(x,y)
    pairs=x[:,0,-3:-1].astype(np.int64)-ALIASES
    increments=(pairs[:,1]-pairs[:,0])%12
    if set(increments)!=set(allowed):
        raise ValueError('ordered role increment differs')
    for row in x.reshape(-1,x.shape[-1]):
        fingerprint=sha256(row.tobytes()).digest()
        if fingerprint in registry:
            raise ValueError('full context wire reused across frozen roles')
        registry.add(fingerprint)
    return {'sha256':panel_pin(x,y),'groups':len(x),'wire_rows':x.shape[0]*8,'width':x.shape[-1],
            'first_alias_counts':np.bincount(pairs[:,0],minlength=12).tolist(),'second_alias_counts':np.bincount(pairs[:,1],minlength=12).tolist(),
            'increment_counts':dict(sorted(Counter(map(str,increments)).items())),
            'target_sham_ordinal_gap_tokens':dict(sorted(Counter(map(str,abs(first[:,0]-sham[:,0]))).items())),
            'exact_target_sham_distance_ties':int((first==sham).sum())}


def fit_development_source(p):
    d=p['data']; seen=set()
    train={str(seed):source_info(*fit(p,seed),d['train_increments'],seen) for seed in p['paired_seeds']}
    dev={str(w):source_info(*panel(p,'dev',w),d['dev_increments'],seen) for w in d['widths']}
    fit_order={tuple(map(int,pair)) for pair in roster(d['train_increments'])}
    novel_order={tuple(map(int,pair)) for pair in roster(d['held_increments'])}
    coverage={'fit_directed_pairs':len(fit_order),'fit_unordered_pairs':len({tuple(sorted(pair)) for pair in fit_order}),
              'held_novel_directed_pairs':len(novel_order),'held_novel_direct_overlap':len(fit_order&novel_order),
              'held_novel_reverse_present_in_fit':len({(b,a) for a,b in novel_order}&fit_order)}
    return {'fit':train,'development':dev,'fingerprint_unique_rows':len(seen),'ordered_pair_plan':coverage,'held_opened':False},seen


def held_source(p,registry):
    d=p['data']; held={}
    for role,inc in [('held_novel',d['held_increments']),('held_familiar',d['train_increments'])]:
        for w in d['widths']:
            held[f'{role}:{w}']=source_info(*panel(p,role,w),inc,registry)
    return held
