# Exact pre-query relay coding with visible host information

A relay maps each source state x to one symbol before learning the later query. The decoder receives that symbol plus the visible host observation h and the query q. The task supplies an admissibility relation and an exact required output for every admitted triple. Two source states conflict exactly when both admit the same (h,q) and their required outputs differ. Because a single decoder gets the same inputs on those worlds if their message agrees, every conflict edge must separate messages. Conversely, edge separation makes each admissible decoder input determine a unique output. The Lean proof constructs a total decoder by choosing any compatible world and using a fallback for impossible inputs.

This is the classical characteristic-graph reduction for one-shot zero-error coding with decoder side information. Witsenhausen formulated the alphabet-size problem for recovering the source. The function-specific version retains an edge only when the shared decoder observation has different requested outputs. Here the relay-specific observation is the pair (h,q). The result concerns distinguishable message states, or colors. Probability, expected code length, block coding and asymptotic rates are outside the statement. [Witsenhausen, 1976](https://ieeexplore.ieee.org/document/1055607/) · [Alon and Orlitsky, source coding and graph entropies](https://web.math.princeton.edu/~nalon/PDFS/entropies3.pdf) · [Charpenay, Le Treust and Roumy, functional zero-error characteristic graph](https://pmc.ncbi.nlm.nih.gov/articles/PMC11049120/)

## Sharp message counts

The source places k distinct codes from an n-code alphabet into k labeled slots. Every slot can later be queried. The host roster arm supplies exactly the unordered k-set of codes without their assignment to slots. The code alphabet has a fixed public order. The encoder stores the permutation relative to the sorted roster and the decoder applies it to the queried slot. Every one of the k! placements of any fixed roster conflicts with every other placement of that roster. Thus exactly k! symbols are necessary and sufficient if at least one roster exists.

When the host observation is constant, every distinct pair of placements has a common query on which it disagrees. The graph is complete and storing the exact placement attains the lower bound n(n−1)…(n−k+1). For k=2 and n≥2 the visible condition needs two message states, one orientation bit. The hidden condition needs exactly n(n−1) states. Both require one pre-query symbol shared by the two possible slot queries. The n=2 case has the same bound in both conditions because the two distinct values force the entire roster. For larger alphabets the same bit can control which code to retrieve only when the decoder already sees the code identities.

The general graph can require more colors than the maximum ambiguity in one observation. In the checked example there are five source states and host h permits exactly states h and h+1 modulo five. The function returns the true state. Each host observation permits two worlds, yet the overlapping constraints form an odd cycle and require three colors. This guards against inferring a global alphabet limit from maximum per-observation size alone.

## Mechanistic scope

Control whether the exact unordered roster survives to the receiver independently of the relay symbol. A retained symbol may carry assignment rather than payload identities if the host already carries the latter. The result neither identifies an empirical representation nor bounds neural width without a justified finite distinguishable-state model. It assumes deterministic unlimited decoders, exact outputs and the same allowed future query set in every compared world. Earlier KAM collision lemmas concern individual collisions or corresponding accuracy. The relay replacement proof concerns causal attribution under a changed computation. Those results remain separate from a sharp alphabet bound for prescribed decoder visibility.

## Replay

Use Lean 4.23.0, built Mathlib commit 37df177aaa770670452312393d4e84aaad56e7b6 and Python 3.9 or later.

```sh
sh check.sh /absolute/path/to/mathlib /absolute/path/to/lean/bin/lean python3
```

The replay compiles with warnings as errors, checks every public theorem's standard axioms and independently enumerates the finite roster and overlapping-host fixtures. [Lean proof](PreQueryRelay.lean) · [Exact finite replay](exact-fixture.json)
