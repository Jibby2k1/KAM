# A new watch dataset for motion prediction

We prepared 22,776 held windows from **45 people**, giving 182,208 next-symbol predictions per model start at the eight fixed positions. Two separate participants supplied 1,024 calibration windows. No model scores entered selection.

The source is Gary Weiss (2019), [WISDM Smartphone and Smartwatch Activity and Biometrics Dataset](https://doi.org/10.24432/C5HK59), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used the watch accelerometer’s first axis in file order. Activity changes mark boundaries only. Neither activity nor demographic attributes are prediction inputs.

UCI describes nominal 20 Hz sampling. We fixed an inclusive 25–75 ms continuity rule before opening the recordings. Four of the 51 people had median spacing near 20 ms, corresponding to about 50 Hz. None supplied a continuous 66-reading block under that rule. This exclusion followed from time spacing alone. Retained participants had medians of 49.92–49.99 ms. Results on this panel cannot establish transfer to the excluded sampling rate.

The 51 files contained 3,777,046 rows. We took nonoverlapping 66-reading blocks inside continuous runs and selected up to 512 per person at equally spaced midpoint ranks. Of 24,064 selected blocks, 264 repeated an exact 32-reading span in an earlier retained block from the same person. We discarded these without replacement. None matched phone training. The first two participant IDs supplied all 15 change quantiles, with ties assigned by left insertion. Every remaining block passed the 32-symbol screen against phone training, calibration and earlier test blocks. The strict and full held sets coincide.

A second parser reproduced every selection, exclusion, threshold and symbol. Only calibration and held inputs were prepared. The verified [source ZIP](https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip) had SHA-256 `6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469`.
