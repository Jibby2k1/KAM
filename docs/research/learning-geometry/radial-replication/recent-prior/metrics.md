| Scorer | Visible range and prior | Plain PPL | Signed PPL | Clamped PPL |
|---|---|---:|---:|---:|
| dot | Three tokens | 125.98 | 125.03 | 125.86 |
| dot | Full | 145.36 | 145.41 | 145.48 |
| dot | Full with recent prior | 136.32 | 135.59 | 136.19 |
| dot | Full with spread prior | 148.05 | 147.91 | 147.91 |
| radial | Three tokens | 125.67 | 124.95 | 125.55 |
| radial | Full | 144.57 | 144.38 | 144.58 |
| radial | Full with recent prior | 134.51 | 134.22 | 134.42 |
| radial | Full with spread prior | 147.86 | 147.76 | 147.72 |

Perplexity is the exponential of mean calibrated loss. Signed and clamped models both clamp current-token weights at inference. The reference cells reuse the same starts, orders and documents.

| Scorer and comparison | Saving in millinats [adjusted bounds] | Log rank saving [adjusted bounds] |
|---|---:|---:|
| dot-full-plain | 64.23828 [49.83198, 79.25937] | 0.05089 [0.04057, 0.05970] |
| dot-local-plain | -78.85917 [-94.91958, -60.15693] | -0.05117 [-0.06185, -0.03921] |
| dot-spread-plain | 82.59167 [71.38820, 101.34000] | 0.06180 [0.05383, 0.07302] |
| dot-clamp | 4.39973 [1.53436, 7.39135] | 0.00302 [0.00152, 0.00476] |
| dot-local-ss | -81.05557 [-97.07496, -62.96417] | -0.05101 [-0.06140, -0.03927] |
| dot-interaction | 3.92318 [-0.34851, 9.97939] | 0.00270 [0.00007, 0.00615] |
| dot-plain | 5.34488 [2.96788, 7.79891] | 0.00362 [0.00215, 0.00505] |
| radial-full-plain | 72.14865 [59.23527, 83.04214] | 0.05673 [0.04800, 0.06472] |
| radial-local-plain | -67.96771 [-79.15885, -56.86820] | -0.04447 [-0.05401, -0.03556] |
| radial-spread-plain | 94.64159 [82.49388, 107.26797] | 0.07142 [0.06159, 0.08255] |
| radial-clamp | 1.51123 [-0.62066, 4.54262] | 0.00107 [-0.00023, 0.00269] |
| radial-local-ss | -71.59424 [-82.66269, -60.40060] | -0.04556 [-0.05463, -0.03700] |
| radial-interaction | 0.18846 [-3.04943, 4.18824] | 0.00034 [-0.00210, 0.00258] |
| radial-plain | 2.13152 [-0.20550, 4.64877] | 0.00147 [0.00025, 0.00316] |
