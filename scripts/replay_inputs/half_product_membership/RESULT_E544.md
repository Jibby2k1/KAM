# Exact half-product membership on frozen E534 fits

The exact replay matched the archived input, start and saved-state hashes. It checked all 1,920 states from 384 original generated fit tapes and all 32 original observed edges per state. The diagnostic uses no held scores or labels. Every exact near-optimum classification agreed with the originally logged floating-point one.

| Graph and starter | First inside at 50 | First inside at 200 | Never inside at saved ages | Final exact near-optimum |
| --- | ---: | ---: | ---: | ---: |
| Connected, full chart | 48/48 | 0 | 0 | 48/48 |
| Connected, weak aligned | 20/48 | 1/48 | 27/48 | 21/48 |
| Connected, random or weak placebo, each | 0 | 0 | 48/48 | 0 |
| Disconnected, full chart | 48/48 | 0 | 0 | 48/48 |
| Disconnected, weak aligned | 26/48 | 2/48 | 20/48 | 28/48 |
| Disconnected, random or weak placebo, each | 0 | 0 | 48/48 | 0 |

No arm began inside the closed region. The full-chart starting states already had every observed sign correct in all worlds. All four arms had zero near-optimum worlds at age 50. At age 800 every inside world was near-optimal at the exact objective-gap threshold of 1/1,000,000, and the classifications were the same at age 2,000. No entrant later left at a recorded age. This separates the observed sign pattern, the first saved half-product membership and the later near-optimum objective.

At the final age, connected weak alignment had **9/24** inside in observed world 0 and **12/24** in world 1, including **7/24** seeds where both were inside. Disconnected weak alignment had **14/24** in each repeated world. All final full-chart and all entering weak-aligned states had the canonical observed-chart signs. Remaining random, placebo and aligned misses had mixed signs within at least one component. The aggregate reports each world and all paired seed denominators separately.

Membership is the exact dyadic inequality `min(y*u*v) >= 1/2`. E537 establishes objective geometry in the specified positive log chart. This retrospective sample leaves Adam's between-age path, region invariance and convergence guarantees untested. [Prospective](PROSPECTIVE_E544.md) · [Exact aggregate](generated-e544-v1.safe.json)
