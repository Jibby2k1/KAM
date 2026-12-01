"""Construct prefix counterfactuals for a first-order Markov posterior."""

import numpy as np
from numpy.typing import NDArray


def transitions(symbols: NDArray[np.int64], states: int) -> NDArray[np.int64]:
    codes=states*symbols[:-1]+symbols[1:]
    return np.bincount(codes,minlength=states**2).reshape(states,states)


def permute_euler_trail(symbols: NDArray[np.int64], states: int,
                        rng: np.random.Generator) -> NDArray[np.int64]:
    """Vary traversal order while preserving every directed edge and endpoints."""
    outgoing=[[] for _ in range(states)]
    for a,b in zip(symbols[:-1],symbols[1:],strict=True):
        outgoing[a].append(int(b))
    for items in outgoing:
        rng.shuffle(items)
    stack=[int(symbols[0])]
    reverse=[]
    while stack:
        if outgoing[stack[-1]]:
            stack.append(outgoing[stack[-1]].pop())
        else:
            reverse.append(stack.pop())
    output=np.asarray(reverse[::-1],dtype=np.int64)
    assert len(output)==len(symbols) and output[0]==symbols[0] and output[-1]==symbols[-1]
    return output


def last_posterior(batch: NDArray[np.int64], states: int, prior: float = .5) -> NDArray[np.float64]:
    current=batch[:,-1]
    successor=np.eye(states)[batch[:,1:]]
    use=batch[:,:-1]==current[:,None]
    counts=(successor*use[:,:,None]).sum(axis=1)+prior
    return counts/counts.sum(axis=1,keepdims=True)


def js(p: NDArray, q: NDArray) -> NDArray:
    mean=.5*(p+q)
    return .5*(p*np.log(p/mean)+q*np.log(q/mean)).sum(axis=-1)


def triple(symbols: NDArray[np.int64], states: int, suffix: int, rng: np.random.Generator):
    cut=len(symbols)-suffix
    base=last_posterior(symbols[None,:],states)
    chosen_euler=None
    for _ in range(12):
        trial=np.concatenate((permute_euler_trail(symbols[:cut+1],states,rng)[:-1],symbols[cut:]))
        if np.count_nonzero(trial!=symbols) >= 8:
            chosen_euler=trial
            break
    if chosen_euler is None:
        return None
    chosen_alt=None
    for _ in range(12):
        trial=symbols.copy()
        rng.shuffle(trial[1:cut])
        truth=last_posterior(trial[None,:],states)
        if np.count_nonzero(trial!=symbols) >= 8 and float(js(base,truth)[0]) >= .02:
            chosen_alt=trial
            break
    if chosen_alt is None:
        return None
    stacked=np.stack((symbols,chosen_euler,chosen_alt))
    assert np.all(stacked[:,cut:]==symbols[cut:])
    assert np.all(np.sort(stacked,axis=1)==np.sort(symbols))
    assert np.array_equal(transitions(symbols,states),transitions(chosen_euler,states))
    assert np.array_equal(last_posterior(chosen_euler[None,:],states),base)
    return stacked
