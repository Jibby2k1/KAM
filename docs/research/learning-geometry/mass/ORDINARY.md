# Earlier decoder check

The same intervention passed with three ordinary short decoders frozen at step 8,704. They used a different training history from the main decoder. All methods were refitted from scratch on identical opened panels. These data are shared with the main study, so this is a check on sensitivity to the underlying decoder.

![Earlier decoder results](ordinary.png)

| Panel | Overall gain | Saved nonrepeat loss | Repeat gain | Gain vs uniform scaling |
|---|---:|---:|---:|---:|
| Web | 31.6 [28.4, 35.0] | 56.1 [50.8, 61.4] | 16.7 | 32.4 |
| APNIC | 36.7 [33.6, 40.1] | 41.4 [35.2, 47.2] | 33.7 | 44.7 |
| DataCite | 41.4 [37.1, 46.2] | 28.0 [18.3, 35.9] | 49.4 | 59.7 |

Values are millinats saved per relevant target with paired 95% host or date intervals for the two primary endpoints. The gate beat both incorrect-value assignments and no memory in every seed, with positive lower endpoints on every panel. Compared with calibrated copy, the learned gate reduced average nonrepeat penalties from 170.3 to 114.2 on Web, 163.1 to 121.6 on APNIC and 160.9 to 132.9 on DataCite.

DataCite demonstrates why the gate can help. It increased average memory weight on repeat targets from 17.2% to 21.1% and reduced it on nonrepeats from 13.3% to 10.4%. These strata are defined after prediction. The model never sees the answer when choosing its weight. Conditional on the true token being in the bank but missing from the one-token candidates, the gate still incurred extra loss versus calibrated copy on average. This subgroup cost 2.4 millinats per all DataCite targets.

Uniformly reducing copying to match the gate's calibration damage protected nonrepeats more on all three panels, at a cost in overall loss. The unconstrained calibration selected the same offsets as the constrained rule in all three ordinary fits.

[Scores](ordinary.json) · [Training](ordinary-training.png) · [Method](METHOD.md)
