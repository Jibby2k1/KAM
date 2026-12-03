"""Exact generated intervention plans for the E663 frozen physical geometry."""

from bisect import bisect_left
from collections import Counter
import ctypes as c
from dataclasses import dataclass
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product

import numpy as np

import cubature_e662 as cubature
import ray_bf16_e655 as oracle
import renderer_e659 as ray
import represented_e632 as old
from engineering_e663 import basis_weights

BANDS, BATCH, FULL_SHAPE, POSITIONS = old.BANDS, old.BATCH, old.FULL_SHAPE, old.POSITIONS
SIZE=ray.MAX_BAND
SHAPE=(BATCH,7,old.HIDDEN)
ROLES=old.ROLES
DOMAIN='kam-e663-family-source-v1'
STRATA=tuple(''.join(map(str,s)) for s in product((0,1),repeat=3))


def need(valid, label):
    if not valid:
        raise ValueError('e663-'+label)


def source_roster(role):
    families=ROLES[role]
    def digest(tag,i):
        return sha256(f'{DOMAIN}|{tag}|{role}|{i}'.encode('ascii')).hexdigest()
    ranked=sorted(range(families),key=lambda i:(digest('cell',i),i))
    strata={i:STRATA[j//(families//8)] for j,i in enumerate(ranked)}
    return tuple(digest('family',i) for i in range(families)),tuple(strata[i] for i in range(families))


def bitmask(digits,k):
    if k==0:
        return bytes(digits.shape[0]//8)
    column,bit=divmod(k-1,64)
    return np.packbits((digits[:,column]>>bit)&1,bitorder='little').tobytes()


def state_words(lower,upper,packed):
    carries=np.unpackbits(np.frombuffer(packed,dtype='u1'),bitorder='little').reshape(SHAPE)
    return np.where(carries,upper,lower)


@dataclass(frozen=True)
class MenuPlan:
    depth:int
    lower:np.ndarray
    upper:np.ndarray
    masks:tuple[bytes,...]
    members:tuple[bytes,...]
    hashes:tuple[str,...]
    changed:tuple[int,...]
    best_probe:int
    qualification:tuple[tuple[bool,Q,Q],...]

    def words(self,i):
        need(type(i) is int and 0<=i<len(self.members),'exact-menu-support-ordinal')
        words=state_words(self.lower,self.upper,self.masks[i])
        need(sha256(words.tobytes()).hexdigest()==self.hashes[i],'issued-weighted-state-prelocked-bits')
        return words


@dataclass(frozen=True)
class Prepared:
    family:str
    role:str
    hosts:np.ndarray
    ray_words:np.ndarray
    menus:tuple[MenuPlan,MenuPlan]

    def operands(self,layout,position,action):
        need(type(layout) is int and layout in (0,1) and position in BANDS,'registered-absolute-band-and-layout')
        host=self.hosts[layout]
        rows=BANDS[position]
        if action=='same-world':
            return host,np.ascontiguousarray(np.take(host,rows,axis=1))
        kind,i=action
        if kind=='weighted':
            need(position==POSITIONS[layout],'weighted-only-at-menu-occupied-band')
            return host,self.menus[layout].words(i)
        need(kind=='raw' and type(i) is int and 1<=i<=4,'registered-raw-quarter-dose')
        if i==4:
            return host,np.ascontiguousarray(np.take(host[np.arange(BATCH)^1],rows,axis=1))
        return host,np.ascontiguousarray(self.ray_words[layout,POSITIONS.index(position),i-1])


def wide_brackets(h,d,lo,hi,digits,budget):
    depth=0
    for i,(a,b) in enumerate(zip(map(int,h),map(int,d),strict=True)):
        if i%256==0:
            budget.bound()
        lower,upper,dl,du=cubature.brackets(a,b)
        lo[i],hi[i]=lower,upper
        digits[i]=0
        if dl or du:
            p=Q(dl,dl+du)
            word=0
            for j in cubature.bits(p):
                word|=1<<(j-1)
                depth=max(depth,j)
            digits[i]=np.frombuffer(word.to_bytes(32,'little'),dtype='<u8')
        # Independently verify the produced finite words and full dyadic endpoint equation.
        mid=oracle.unit_value(a)+oracle.unit_value(b)
        l,r=oracle.unit_value(int(lo[i])),oracle.unit_value(int(hi[i]))
        if l==r:
            need(2*l==mid and not digits[i].any(),'exact-wide-represented-midpoint')
            need(lo[i]==hi[i] and (lo[i]==a if a==b else l!=0 or lo[i]==0),'exact-wide-midpoint-zero-bits')
            continue
        index=bisect_left(oracle.VALUES,l)
        need(index+1<len(oracle.VALUES) and oracle.VALUES[index+1]==r and 2*l<mid<2*r and
             min(oracle.unit_value(a),oracle.unit_value(b))<=l<=r<=max(oracle.unit_value(a),oracle.unit_value(b)) and
             (l!=0 or lo[i]==0) and (r!=0 or hi[i]==0),'exact-wide-adjacent-bracket-words')
        bits=int.from_bytes(digits[i].tobytes(),'little')
        q=Q()
        while bits:
            pick=bits&-bits
            q+=Q(1,1<<pick.bit_length())
            bits-=pick
        need(q*(2*(r-l))==mid-2*l,'exact-wide-represented-centroid')
    return depth


class Audit:
    def __init__(self):
        self.raw={}; self.weighted={}; self.joint={}
        self.states=sha256(); self.strata=sha256()
        self.depths=Counter(); self.support=Counter(); self.unmerged=0
        self.raw_wide=0; self.weighted_wide=0
        self.planned=0; self.visited=0

    @staticmethod
    def scope(table,key):
        return table.setdefault(key,Counter())

    @staticmethod
    def count(stats,eligible,**details):
        stats['covered']+=1
        stats['qualified']+=eligible
        for label,value in details.items():
            stats[label]+=value

    def add(self,family,role,stratum,plan,ray_evidence):
        self.visited+=1
        self.strata.update((stratum+'\n').encode('ascii'))
        self.states.update(f'{role}|{family}|{stratum}\n'.encode('ascii'))
        self.states.update(memoryview(plan.hosts))
        self.states.update(memoryview(plan.ray_words))
        for r,v,p in product(range(2),range(BATCH),range(2)):
            menu=r==p
            kind='menu' if menu else 'neutral'
            physical=f'{POSITIONS[p]}:{kind}'
            stratum_key=f'{stratum}:{kind}'
            details=ray_evidence[r,v,p]
            for k in (physical,stratum_key):
                stats=self.scope(self.raw,k)
                self.count(stats,details['ray_qualified'],zero=details['zero'],
                           signed_zero_only=details['signed_zero_only'],
                           endpoint_signed_zero_differences=details['endpoint_signed_zero_differences'])
                for i,(a,b) in enumerate(ray.COLLISIONS):
                    stats[f'collision_{a}_{b}']+=int(bool(details['collision_mask']&(1<<i)))
                for label in ('point_relative_square','orthogonal_relative_square'):
                    for i,ratio in enumerate(details.get(label,())):
                        label_i=f'{label}_{i}_ceiling_nano'
                        stats[label_i]=max(stats[label_i],(-(-ratio.numerator*10**9//ratio.denominator)))
            if menu:
                passed,expected,maximal=plan.menus[r].qualification[v]
                for k in (POSITIONS[p],stratum):
                    stats=self.scope(self.weighted,k)
                    self.count(stats,passed,zero=details['zero'],signed_zero_only=details['signed_zero_only'])
                    for label,ratio in (('expected',expected),('maximal',maximal)):
                        stat=label+'_relative_square_ceiling_nano'
                        stats[stat]=max(stats[stat],-(-ratio.numerator*10**9//ratio.denominator))
                    self.count(self.scope(self.joint,k),passed and details['ray_qualified'])
        for m in plan.menus:
            self.depths[str(m.depth)]+=1
            self.support[str(len(m.members))]+=1
            self.unmerged+=m.depth+1
            self.planned+=len(m.members)
            self.states.update(m.depth.to_bytes(2,'little'))
            for membership,digest in zip(m.members,m.hashes,strict=True):
                self.states.update(membership)
                self.states.update(bytes.fromhex(digest))

    def seal(self,role):
        n=ROLES[role]
        need(self.visited==n and sum(self.depths.values())==sum(self.support.values())==2*n
             and sum(int(s)*c for s,c in self.support.items())==self.planned,'complete-exact-role-support')
        def check(table,positions,strata,npos,nstrata):
            need(set(table)==set(positions)|set(strata)
                 and all(table[x]['covered']==npos for x in positions)
                 and all(table[x]['covered']==nstrata for x in strata),'complete-fixed-live-group-denominators')
            position=all(100*table[x]['qualified']>=95*table[x]['covered'] for x in positions)
            stratum=all(100*table[x]['qualified']>=90*table[x]['covered'] for x in strata)
            return {'by_position':position,'by_stratum':stratum,'pass':position and stratum}
        a=check(self.raw,tuple(f'{p}:{kind}' for p,kind in product(POSITIONS,('menu','neutral'))),
                tuple(f'{s}:{kind}' for s,kind in product(STRATA,('menu','neutral'))),8*n,2*n)
        b=check(self.weighted,POSITIONS,STRATA,8*n,2*n)
        j=check(self.joint,POSITIONS,STRATA,8*n,2*n)
        return {'raw_groups':self.raw,'weighted_groups':self.weighted,'joint_menu_groups':self.joint,
                'engagement':{'raw':a,'weighted':b,'joint':j},
                'complete_layouts':2*n,'unmerged_states':self.unmerged,'merged_states':self.planned,
                'denominator_exponent_histogram':self.depths,'merged_support_histogram':self.support,
                'source_stratum_order_sha256':self.strata.hexdigest(),'represented_state_plan_sha256':self.states.hexdigest(),
                'raw_wide_bands':self.raw_wide,'weighted_wide_bands':self.weighted_wide,
                'host_and_issued_bits_prechecked':True,'every_coordinate_exact_centroid_and_partition_checked':True}


class Worker:
    def __init__(self,library,budget):
        self.raw=ray.Worker(library)
        self.cub=cubature.Worker(library)
        self.budget=budget
        self.lib=self.cub.lib
        args=[c.c_void_p,c.c_void_p,c.c_size_t,c.c_void_p,c.c_void_p,c.c_void_p]
        self.lib.e663_brackets.argtypes=self.lib.e663_audit_brackets.argtypes=args
        self.lib.e663_brackets.restype=self.lib.e663_audit_brackets.restype=c.c_int

    def bracket_arrays(self,h,d,lo,hi,digits):
        self.budget.bound()
        args=(h.ctypes.data,d.ctypes.data,len(h),lo.ctypes.data,hi.ctypes.data,digits.ctypes.data)
        ran=self.lib.e663_brackets(*args)
        if ran==-1:
            return wide_brackets(h,d,lo,hi,digits,self.budget)
        need(0<=ran<=254 and self.lib.e663_audit_brackets(*args)==ran,'independent-exact-common-bf16-centroid')
        return ran

    def menu(self,h,d,audit):
        lo=np.empty(SHAPE,dtype='<u2')
        hi=np.empty_like(lo)
        digits=np.empty((BATCH,SIZE,4),dtype='<u8')
        depth=0
        qualifications=[]
        for v in range(BATCH):
            a,b=h[v].ravel(),d[v].ravel()
            n=self.bracket_arrays(a,b,lo[v].ravel(),hi[v].ravel(),digits[v])
            exact=self.cub.band(a,b,self.budget)
            audit.weighted_wide+=int(exact.route=='wide-python')
            depth=max(depth,n)
            need(n==max((p.denominator.bit_length()-1 for p in exact.thresholds()),default=0),
                 'independent-binary-denominator-depth')
            _,maximum=exact.radii()
            if exact.raw:
                qualifications.append((64*maximum<=exact.raw,Q(exact.expected_four,4*exact.raw),
                                       Q(maximum,4*exact.raw)))
            else:
                need(maximum==exact.expected_four==0,'exact-zero-weighted-band-state')
                qualifications.append((False,Q(),Q()))
        flat=digits.reshape(BATCH*SIZE,4)
        masks={}
        for k in range(depth+1):
            self.budget.bound()
            packed=bitmask(flat,k)
            masks[packed]=masks.get(packed,0)|(1<<k)
        encoded=tuple(n.to_bytes(32,'little') for n in masks.values())
        weights=basis_weights(encoded,depth)
        need(len(weights)==len(masks),'exact-positive-merged-weight-recheck')
        changed=[]
        hashes=[]
        for mask,membership in zip(masks,encoded,strict=True):
            for k in range(depth+1):
                if (membership[k//8]>>(k%8))&1:
                    need(mask==bitmask(flat,k),'complete-basis-mask-centroid-replay')
            self.budget.bound()
            point=state_words(lo,hi,mask)
            changed.append(int(np.count_nonzero(point!=h)))
            hashes.append(sha256(point.tobytes()).hexdigest())
        lo.flags.writeable=hi.flags.writeable=False
        return MenuPlan(depth,lo,hi,tuple(masks),encoded,tuple(hashes),tuple(changed),
                        max(range(len(changed)),key=lambda i:(changed[i],-i)),tuple(qualifications))

    def prepare(self,role,family,stratum,captured,audit):
        need(type(captured) is np.ndarray and captured.shape==(2,*FULL_SHAPE)
             and captured.flags.c_contiguous and old.finite_bf16(captured),'complete-two-layout-bf16-capture')
        viewed=captured.reshape(2,2,2,2,old.WIDTH,old.HIDDEN)
        need(np.array_equal(viewed[:,:,0,:,:old.QUERY_START],viewed[:,:,1,:,:old.QUERY_START])
             and np.array_equal(viewed[0,:,:,:,:45],viewed[1,:,:,:,:45]),'old-query-and-layout-prefix-bits')
        h=np.array(captured,dtype='<u2',order='C',copy=True)
        raw=np.empty((2,2,3,BATCH,7,old.HIDDEN),dtype='<u2')
        details={}
        menus=[]
        for r,p in product(range(2),repeat=2):
            rows=BANDS[POSITIONS[p]]
            state=np.take(h[r],rows,axis=1)
            donor=state[np.arange(BATCH)^1]
            for v in range(BATCH):
                a,b=state[v].ravel(),donor[v].ravel()
                value=self.raw.render(a,b,None,self.budget)
                checked=self.raw.audit(a,b,None,value,self.budget)
                audit.raw_wide+=int(checked.route=='wide-python')
                raw[r,p,:,v]=value.reshape((3,7,old.HIDDEN))
                details[r,v,p]=checked.evidence()
            if r==p:
                menus.append(self.menu(state,donor,audit))
        h.flags.writeable=raw.flags.writeable=False
        result=Prepared(family,role,h,raw,tuple(menus))
        audit.add(family,role,stratum,result,details)
        return result
