"""Exact generated pair-graph exposure and finite score identifiability."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product

import numpy as np

SEEDS = (603031, 603047, 603059, 603071, 603097)
GAUGES = ("canonical", "half_flip")
REGIMES = ("covered", "blocked")
SOURCE_ROLES = ("covered", "blocked", "validation", "within", "cross")
PRIME = 65537
FACTOR_SCALE = 16384
FEATURE_SCALE = 8
STRICT_THRESHOLD = 1e-9


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Specification:
    vertices: int
    half: int
    covered_stop: int
    diagonal_stop: int
    dev_stop: int
    held_stop: int
    adam_steps: int
    rank: int = 3

    @property
    def dims(self):
        return 2*self.half


FULL = Specification(48,6,12,24,32,44,384)
TOY = Specification(16,3,4,8,10,16,96)


@dataclass(frozen=True)
class Codes:
    query: np.ndarray
    key: np.ndarray
    factors: tuple
    spec: Specification


@dataclass(frozen=True)
class Panel:
    query: np.ndarray
    left: np.ndarray
    right: np.ndarray
    group: np.ndarray
    cases: np.ndarray
    raw_delta: np.ndarray

    @property
    def size(self):
        return len(self.group)

    def feature_matrix(self):
        dims=self.query.shape[-1]
        diff=self.left-self.right
        return (self.query[:,:,None]*diff[:,None,:]).reshape(self.size,dims*dims)

    def targets(self, gauge):
        require(gauge in GAUGES,"unregistered teacher gauge")
        same=self.cases[:,0]==self.cases[:,2]
        return self.raw_delta if gauge=="canonical" else np.where(same,self.raw_delta,-self.raw_delta)

    def scalar_margin(self, gauge):
        return self.targets(gauge)/(FEATURE_SCALE**2*FACTOR_SCALE**2)


def pin(array):
    values=np.ascontiguousarray(array)
    return sha256(f"{values.shape}|{values.dtype.str}|".encode("ascii")+values.tobytes()).hexdigest()


def modular_rank(matrix, prime=PRIME):
    matrix=np.ascontiguousarray(matrix,dtype=np.int64)%prime
    rank=0
    for column in range(matrix.shape[1]):
        choices=np.flatnonzero(matrix[rank:,column])
        if not len(choices):
            continue
        i=rank+int(choices[0])
        matrix[[rank,i]]=matrix[[i,rank]]
        inv=pow(int(matrix[rank,column]),-1,prime)
        pivot=(matrix[rank,column:]*inv)%prime
        matrix[rank,column:]=pivot
        if rank+1<len(matrix):
            rows=matrix[rank+1:,column:]
            coeff=rows[:,0:1].copy()
            rows[:]=(rows-coeff*pivot)%prime
        rank+=1
        if rank==len(matrix):
            break
    return rank


def codebook(seed, spec):
    gen=np.random.Generator(np.random.PCG64(seed))
    d=spec.dims
    def one():
        z=np.zeros((2,spec.vertices,d),dtype="<i8")
        for t in range(2):
            z[t,:,t*spec.half:(t+1)*spec.half]=gen.integers(
                -FEATURE_SCALE,FEATURE_SCALE+1,(spec.vertices,spec.half))
        flat=z.reshape(-1,d)
        require(np.all(np.any(flat!=0,axis=-1)) and len(np.unique(flat,axis=0))==len(flat),
                "degenerate or duplicate identity features")
        return z
    query,key=one(),one()
    teacher=tuple(gen.integers(-FACTOR_SCALE,FACTOR_SCALE+1,(d,spec.rank),dtype=np.int64)
                  for _ in range(2))
    require(all(modular_rank(a)==spec.rank for a in teacher),"teacher factor rank drift")
    return Codes(query,key,teacher,spec)


def cases(spec,role):
    d,c,dev,last=spec.diagonal_stop,spec.covered_stop,spec.dev_stop,spec.held_stop
    if role=="covered":
        offset=(0,c)
        types=tuple(product((0,1),repeat=2))
    elif role=="blocked":
        offset=(0,d)
        types=((0,0),(1,1))
    elif role=="validation":
        offset=(d,dev)
        types=((0,0),(1,1))
    elif role in ("within","cross"):
        offset=(dev,last)
        types=((0,0),(1,1)) if role=="within" else ((0,1),(1,0))
    else:
        raise ValueError("unregistered pair source role")
    require(0<=offset[0]<offset[1]<=spec.vertices and (offset[1]-offset[0])%2==0,
            "incomplete mirrored cyclic candidate pairs")
    return np.asarray([(a,i,b,(i+t)%spec.vertices,(i+t+1)%spec.vertices)
                       for a in (0,1) for i in range(spec.vertices) for aa,b in types if a==aa
                       for t in range(offset[0],offset[1],2)],dtype="<i8")


def panel(codes,role):
    ids=cases(codes.spec,role)
    a,i,b,j,k=ids.T
    q=codes.query[a,i]
    left=codes.key[b,j]
    right=codes.key[b,k]
    f,g=codes.factors
    left_raw=((q@f)*(left@g)).sum(axis=-1)
    right_raw=((q@f)*(right@g)).sum(axis=-1)
    delta=left_raw-right_raw
    require(np.all(delta!=0),"exact teacher tie would break the frozen comparison")
    sign=np.concatenate((np.ones(codes.spec.half,dtype=np.int64),-np.ones(codes.spec.half,dtype=np.int64)))
    alt_left=((q@(sign[:,None]*f))*(left@(sign[:,None]*g))).sum(axis=-1)
    alt_right=((q@(sign[:,None]*f))*(right@(sign[:,None]*g))).sum(axis=-1)
    factor=np.where(a==b,1,-1)
    require(np.array_equal(alt_left,factor*left_raw) and np.array_equal(alt_right,factor*right_raw)
            and np.array_equal(alt_left-alt_right,factor*delta),"exact gauge score reconstruction")
    return Panel(q,left,right,a*codes.spec.vertices+i,ids,delta)


def edge_set(values):
    return {(int(a),int(i),int(b),int(x))
            for a,i,b,j,k in values for x in (j,k)}


def marginal_counts(values,spec):
    a,i,b,j,k=values.T
    idx=a*spec.vertices+i
    by_query=2*np.bincount(idx,minlength=2*spec.vertices)
    by_key=np.bincount(np.r_[b*spec.vertices+j,b*spec.vertices+k],minlength=2*spec.vertices)
    return by_query,by_key


def geometry(spec):
    tables={r:cases(spec,r) for r in SOURCE_ROLES}
    edges={r:edge_set(v) for r,v in tables.items()}
    m={r:marginal_counts(tables[r],spec) for r in REGIMES}
    require(all(len(v)==2*len(tables[r]) for r,v in edges.items())
            and all(not edges[a]&edges[b]
                for k,a in enumerate(("validation","within","cross"))
                for b in (("validation","within","cross")[k+1:]+REGIMES)),
            "held role uses an observed query-key combination")
    require(len(tables["covered"])==len(tables["blocked"])
            and all(np.array_equal(x,y) and len(np.unique(x))==1
                    for x,y in zip(m["covered"],m["blocked"],strict=True)),
            "unmatched query or key marginal exposure")
    return {r:{"candidate_pairs":len(v),"mirrored_views":2*len(v),"exact_unique_graph_edges":len(edges[r]),
               "ordered_case_layout_sha256":pin(v)} for r,v in tables.items()} | {
           "atoms_per_fit_query":int(m["covered"][0][0]),
           "atoms_per_fit_key":int(m["covered"][1][0]),
           "all_validation_and_held_edges_disjoint_from_both_fits":True,"label_noise":0}


def representation_bound(values, target):
    """Deterministic ceiling on exact visible row collisions, including both orders."""
    left = np.concatenate((values.query,values.left,values.right),axis=1)
    right = np.concatenate((values.query,values.right,values.left),axis=1)
    observed=np.concatenate((left,right))
    labels=np.concatenate((target,-target))>0
    _,index=np.unique(observed,axis=0,return_inverse=True)
    vs=np.zeros((int(index.max())+1,2),dtype=np.int64)
    np.add.at(vs,(index,labels.astype(np.int64)),1)
    return {"presentations":len(labels),"classes":len(vs),"mixed_classes":int(np.all(vs>0,axis=1).sum()),
            "deterministic_correct_upper_count":int(vs.max(axis=1).sum())}


def identifiability(fits, dev, within, cross, spec):
    d=spec.dims
    train={r:v.feature_matrix() for r,v in fits.items()}
    no_cross=np.equal.outer(np.arange(d)//spec.half,np.arange(d)//spec.half).ravel()
    require(np.all(train["blocked"][:,~no_cross]==0) and np.all(cross.feature_matrix()[:,no_cross]==0)
            and np.all(dev.feature_matrix()[:,~no_cross]==0),"blocked support or held orthogonal support changed")
    expected={"blocked":2*spec.half**2,"covered":d*d}
    rank={r:modular_rank(a) for r,a in train.items()}
    require(rank==expected,"modular design rank fails exact structural support lower bound")
    by_type={}
    for a,b in product((0,1),repeat=2):
        dataset=within if a==b else cross
        want=(dataset.cases[:,0]==a)&(dataset.cases[:,2]==b)
        f=dataset.feature_matrix()[want]
        effective=modular_rank(f)
        require(effective==spec.half**2,"individual held type design is rank-deficient")
        by_type[f"{a}/{b}"]=effective
    projected={"blocked":{"within":0.,"cross":1.},"covered":{"within":0.,"cross":0.}}
    for fit,x in train.items():
        _,_,v=np.linalg.svd(x.astype(np.float64),full_matrices=False)
        basis=v[:rank[fit]]
        for name,p in (("within",within),("cross",cross)):
            h=p.feature_matrix().astype(np.float64)
            error=np.linalg.norm(h-(h@basis.T)@basis)/np.linalg.norm(h)
            require(abs(error-projected[fit][name])<1e-10,"binary64 design projection contradicts exact support")
            projected[fit][name]=float(error)
    require(np.array_equal(fits["blocked"].targets("canonical"),fits["blocked"].targets("half_flip"))
            and np.array_equal(dev.targets("canonical"),dev.targets("half_flip"))
            and np.array_equal(cross.targets("canonical"),-cross.targets("half_flip")),
            "unequal information across the paired blocked gauges")
    observed=representation_bound(cross,cross.raw_delta)
    erased=representation_bound(
        Panel(np.concatenate((cross.query,cross.query)),
              np.concatenate((cross.left,cross.left)),
              np.concatenate((cross.right,cross.right)),
              np.concatenate((cross.group,cross.group)),
              np.concatenate((cross.cases,cross.cases)),
              np.concatenate((cross.raw_delta,-cross.raw_delta))),
        np.concatenate((cross.raw_delta,-cross.raw_delta)))
    require(observed["mixed_classes"]==0 and observed["deterministic_correct_upper_count"]==observed["presentations"]
            and erased["deterministic_correct_upper_count"]*2==erased["presentations"],
            "visible-feature collision controls failed")
    return {"modular_prime":PRIME,"exact_fit_design_rank":rank,"held_individual_type_design_rank":by_type,
            "held_projected_relative_residual_norm":projected,
            "blocked_fit_scalar_margins_and_diagonal_validation_exact_same_across_gauges":True,
            "cross_held_exact_sign_reversal":True,"cross_representation_collision_audit":observed,
            "separate_same_feature_opposite_label_fixture":erased}
