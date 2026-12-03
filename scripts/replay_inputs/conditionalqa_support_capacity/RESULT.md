# A shared residual that preserves ranking and delivers both support sets

The [original exact witness](../conditionalqa_transfer_geometry/RESULT.md) certifies all **401** raw reversals on preserved frozen features and delivers both complete top-five lists on **33** pairs. The fixed follow-up regenerates the exact baseline certificate, then uses the same target labels and candidate banks to test two new score constructions. All 401 raw reversals and every incumbent complete pair must survive.

| Construction | Exact raw reversals | Exact joint top-five delivery | Incumbent completions preserved |
| --- | ---: | ---: | ---: |
| Incumbent raw objective | 401 | 33 | 33 |
| Frontier, full dose | 401 | 123 | 30 |
| Frontier, half dose | 401 | 118 | 33 |
| Slack-aware, full dose | 401 | 164 | 33 |

A support set of size (s) can be complete at five even if as many as (5-s) background rows outrank its weakest support. The slack-aware proposal exploits this room, and the independent verifier sorts every original bank with the stable ordinal rule. The retained witness completes **164/241** size-eligible pairs and **460/802** endpoints. Among the 164 completed pairs, **51** have a support that trails a background item. Such successes would be excluded by demanding every support ahead of every background.

The exact outcome is a constructive lower bound on joint capacity using all target labels. The remaining 77 size-eligible pairs are unresolved by this witness. The frozen transfer study keeps its original score and decision. [Exact receipt](capacity.safe.json) · [Prospective objective and replay](README.md)
