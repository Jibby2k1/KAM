"""Measure full-space cue directions and cross-family neighborhood agreement."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from prepare import CELLS, packed, sha
from run import WALSH, read_features


def neighbors(coordinates, kmax=16):
    direction = coordinates.reshape(-1,coordinates.shape[-1])
    norms = np.linalg.norm(direction,axis=1)
    if (norms <= 1e-12).any():
        raise ValueError("A prompt has no family-centered direction")
    direction /= norms[:,None]
    rows = np.arange(len(direction))
    group = rows//8
    graph = []
    for start in range(0,len(direction),256):
        stop = min(start+256,len(direction))
        score = direction[start:stop]@direction.T
        score[group[start:stop,None] == group[None,:]] = -np.inf
        # Exact row-order tie handling, also at the final global cutoff.
        graph.append(np.argsort(-score,axis=1,kind="stable")[:,:kmax])
    return np.concatenate(graph,axis=0)


def graph_at(nearest, k):
    n = len(nearest)
    src = np.repeat(np.arange(n),k)
    dst = nearest[:,:k].reshape(-1)
    directed = csr_matrix((np.ones(n*k,dtype=np.int8),(src,dst)),shape=(n,n))
    mutual = directed.minimum(directed.T)
    count, components = connected_components(mutual,directed=False)
    sizes = np.bincount(components,minlength=count)
    a,b = mutual.nonzero()
    choose = a<b
    return a[choose],b[choose],{"components":int(count),"singletons":int(np.sum(sizes==1)),
                               "largest_component_fraction":float(sizes.max()/n)}


def measure_geometry(q, k, gold):
    n = len(q)
    centered = q-q.mean(1,keepdims=True)
    coefficients = np.einsum("vc,gvd->gcd",WALSH,q)/8
    np.testing.assert_allclose(np.square(q).sum()/8,np.square(coefficients).sum(),rtol=1e-12)
    score_terms = np.einsum("gcd,gd->gc",coefficients,k[:,0]-k[:,1])*(1-2*gold[:,:1])
    margins = np.einsum("gvd,gd->gv",q,k[:,0]-k[:,1])*(1-2*gold)
    readout_scale = np.linalg.norm(q,axis=2).max(1)*np.linalg.norm(k[:,0]-k[:,1],axis=1)
    assert np.all(abs(score_terms[:,-1]-margins.mean(1)) <= 1e-13*np.maximum(1.,readout_scale))
    terms = []
    for idx, coord in enumerate(CELLS.tolist()):
        if idx == 0:
            continue
        term = coefficients[:,idx]
        mean = np.linalg.norm(term.mean(0))
        rms = np.sqrt(np.square(term).sum(1).mean())
        terms.append({"cues":coord,"vector_rms":float(rms),"direction_consistency":float(mean/rms),
                      "mean_aligned_dot_coefficient":float(score_terms[:,idx].mean())})

    graph = neighbors(centered)
    bits = np.tile(CELLS,(n,1))
    group = np.arange(8*n)//8
    flip = np.random.default_rng(733299).integers(0,2,size=(256,n,3))
    result = {}
    for k_near in (4,8,16):
        first,second,record = graph_at(graph,k_near)
        observed = bits[first]^bits[second]
        observed = np.concatenate((observed,(observed.sum(1)%2)[:,None]),axis=1)
        means = (observed==0).mean(0)
        null = []
        for sample in flip:
            offset = sample[group[first]] ^ sample[group[second]]
            inputs = observed[:,:3]^offset
            parity = (inputs.sum(1)%2)[:,None]
            null.append((np.concatenate((inputs,parity),axis=1)==0).mean(0))
        result[k_near] = record | {"mutual_edges":len(first),"observed_agreement": means.tolist(),
                                   "null_mean_agreement":np.mean(null,axis=0).tolist()}
    return {"families":n,"terms":terms,"graph_label_order":["requested_role","assignment","choice_rule","candidate_parity"],
           "mutual_cosine_graph":result}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("features",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    data, packed_sha, fit_sha = read_features(args.features,"held")
    result = {"study":"kam-natural-e5-cue-geometry-v1","features_sha256":packed_sha,"fit_sha256":fit_sha,
              "source_roles":{name:measure_geometry(*values) for name,values in data.items()}}
    with args.output.open("xb") as handle:
        handle.write(packed(result))
    print(sha(args.output))
