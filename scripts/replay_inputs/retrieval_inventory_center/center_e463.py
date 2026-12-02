"""Frozen single-query scoring with a fit-only inventory center predictor."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np


PENALTIES=(.0001,.001,.01,.10,1.)
D=12
SCALE=20.
PROTOCOL='2debbefbdac97abbf69e7feec126790cd83d88827d11aef3a8647102b6e687aa'


def require(value,code):
    if not value:
        raise ValueError(code)


def wire(data):
    return (json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode('ascii')


def digest(data):
    return sha256(data).hexdigest()


@dataclass(frozen=True)
class Unlabeled:
    role: str
    ids: tuple[int,...]
    keys: np.ndarray
    queries: np.ndarray

    def __post_init__(self):
        n=len(self.ids)
        require(self.keys.shape==(n,12,D) and self.queries.shape==(n,2,D)
                and self.keys.dtype==self.queries.dtype==np.float64 and n>1 and len(set(self.ids))==n
                and np.isfinite(self.keys).all() and np.isfinite(self.queries).all(),
                'e463 fixed unlabeled feature roster and source roles')


def fingerprint(arm):
    return digest(wire([arm.kind])+b''.join(np.asarray(v,dtype='<f8').tobytes()
                  for v in (arm.mean_x,arm.intercept,arm.matrix)))


def pool(keys):
    require(keys.ndim==2 and keys.shape[1]==D and len(keys)>0 and keys.dtype==np.float64 and np.isfinite(keys).all(),
            'e463 complete original key inventory')
    return keys.mean(axis=0)


@dataclass(frozen=True)
class Estimate:
    kind: str
    mean_x: np.ndarray
    intercept: np.ndarray
    matrix: np.ndarray

    def center(self,inventory):
        return self.intercept+(pool(inventory)-self.mean_x)@self.matrix

    def score(self,query,inventory):
        """Accept one inference query. Candidate pooling is independent of that query."""
        require(query.shape==(D,) and query.dtype==np.float64 and np.isfinite(query).all(),
                'e463 score supports exactly one finite native-width query')
        center=self.center(inventory)
        return SCALE*(inventory@query)-SCALE*(inventory@center)


def source_xy(panel,role):
    require(type(panel) is Unlabeled and panel.role==role and role in ('fit','tune'),
            'e463 unlabeled fit and tuning populations only')
    return panel.keys.mean(axis=1),panel.queries.mean(axis=1)


def donors(ids):
    order=sorted(range(len(ids)),key=lambda i:(digest(wire([PROTOCOL,'donor-rotation',ids[i]])),i))
    p=np.empty(len(ids),np.int64)
    p[order]=np.roll(order,-1)
    require(np.array_equal(np.sort(p),np.arange(len(ids))) and np.all(p!=np.arange(len(ids))),
            'e463 deterministic matched no-self donor permutation')
    return p


def solve(fit,penalty,kind):
    x,y=source_xy(fit,'fit')
    require(kind in ('conditional','donor_shuffle') and penalty in PENALTIES,'e463 fixed feature-only ridge grid')
    if kind=='donor_shuffle':
        y=y[donors(fit.ids)]
    mean_x,intercept=x.mean(axis=0),y.mean(axis=0)
    centered=x-mean_x
    gram=centered.T@centered/len(x)+penalty*np.eye(D)
    cross=centered.T@(y-intercept)/len(x)
    coef=np.linalg.solve(gram,cross)
    require(np.isfinite(coef).all() and np.max(abs(gram@coef-cross))<=1e-13,'e463 numerical ridge normal equation check')
    return Estimate(kind,mean_x,intercept,coef)


def zero_or_global(fit,kind):
    x,y=source_xy(fit,'fit')
    require(kind in ('frozen','global'),'e463 frozen comparison')
    center=y.mean(axis=0) if kind=='global' else np.zeros(D)
    return Estimate(kind,x.mean(axis=0),center,np.zeros((D,D)))


def tuning_mse(model,data):
    _,center=source_xy(data,'tune')
    estimates=np.stack([model.center(k) for k in data.keys])
    return float(((estimates-center)**2).sum(axis=1).mean())
