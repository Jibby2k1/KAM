# The biggest parameter jump did not give the most prediction movement per squared step

![Prediction movement on fixed development prefixes](movement.png)

Each step changed the entire vocabulary distribution. We averaged the KL divergence in both directions, in millinats. The last two columns divide each step’s movement by the squared length of its adaptive parameter update before averaging.

|Intervention|Dot|Radial|Dot per squared length|Radial per squared length|
|---|---:|---:|---:|---:|
|Ordinary AdamW|5.716|4.951|11.775|10.259|
|Rescale both averages|7.154|6.340|12.497|11.154|
|Rescale squared gradients alone|9.210|9.128|10.541|8.425|
|Constant multiplier|6.400|5.438|11.686|9.963|

Both averages versus squared gradients alone reduced raw movement by 2.056 [1.446, 2.999] for dot and 2.788 [1.718, 4.216] for radial. The normalized contrast went the other way, increasing by 1.956 [1.084, 2.759] and 2.730 [1.896, 3.676]. These passed [the margin and multiplicity checks](STATS.md) across six starts and four orders. [All 20 tests](tests.csv).

The time course matters. At the first edited step the squared-gradient intervention moved radial predictions by 213.26 millinats versus 7.71 for ordinary AdamW. Over steps 49–128 it averaged 4.30 versus 4.92. This later slice was chosen after inspection and is descriptive. [Phase means](phase.csv).

|Source and scorer|Ordinary|Both|Squared only|Constant|
|---|---:|---:|---:|---:|
|Reuters dot|4.829|6.026|7.740|5.367|
|BillSum dot|6.602|8.282|10.680|7.434|
|Reuters radial|4.574|5.817|7.718|5.071|
|BillSum radial|5.329|6.863|10.538|5.804|

These are 32 fixed development windows at eight prefix lengths. All share short runs with training. There are no labels or fresh accuracy claims. Normalization leaves direction, changing weights, decay and curvature entangled. The [Lean results](proof/README.md) explain what distribution movement measures in exact arithmetic. The [audit](independent.log) reproduced 18,432 summaries and all paired decisions from per-prefix aggregates. Raw logits were unavailable for independent reconstruction. The 24 paired jobs used 646 aggregate L4 seconds.
