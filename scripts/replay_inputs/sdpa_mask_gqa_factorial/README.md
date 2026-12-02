# E406 · Mask and grouped-query SDPA dispatch on two GPUs

Generated BF16 attention Q/K/V values stay fixed. Only the mask argument and the grouping of the same key/value data change. A single non-target row becomes left-padded in the explicit-mask condition. Every target causal allowance remains identical. CPU/CUDA profiling and warmed repeats preserve target output bits for every supported case. [Scope and controls](stage-v1/PROSPECTIVE_E406.md)

| Default dispatch | Native grouped-query heads | Repeated K/V heads |
| --- | --- | --- |
| Implicit causal mask | Flash | Flash |
| Explicit mask with one padded peer | Math | Efficient |

The same observed ATen backend pattern holds on **both** L4 and RTX PRO 6000 across widths 64, 128, 256 and 512. Repeating K/V with the implicit Flash path changes zero target outputs relative to native grouped-query Flash. With the explicit mask and repeated K/V, the width-512 operation differs from the implicit native Flash anchor at **690,941/2,097,152** target elements on L4 and **690,707/2,097,152** on RTX. The median synchronized operator clocks at that width are **397 versus 1,476 µs** on L4 and **111 versus 378 µs** on RTX for the Flash-native and efficient-repeated default paths. The same tensor problem can have both a different reduction program and a different cost.

The profiler observes dispatched backend operations for generated tensors. This is neither a real model timing nor a guarantee that a shared forced backend reproduces all historical score bits. [L4 receipt](l4.safe.json) · [RTX receipt](rtx.safe.json) · [Native attention-context diagnostic](../dream_peer_mask_geometry/README.md)

[Course figure and worked packing example](https://www.raulv.dev/KAM/attention.html#peer-padding) · [Reproduce the plot](plot_dispatch.py)
