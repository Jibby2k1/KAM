# A larger average multiplier helped. The precise schedule remains uncertain.

We used training measurements from 48 earlier matched fits. At each update from 33 to 128 we took the geometric mean ratio of the adaptive step lengths after rescaling versus ordinary Adam. We froze those 96 numbers before seeing any outcomes in the new training mix. The new network multiplies its own adaptive update by this predetermined factor and applies weight decay separately.

![Prior step length ratios with the frozen, constant and reversed schedules](schedule.png)

| Update 128 perplexity | Ordinary | Frozen | Constant | Reversed | Rescale both moments once |
|---|---:|---:|---:|---:|---:|
| Dot | 249.00 | 240.11 | 240.90 | 244.41 | 238.43 |
| Radial | 248.78 | 239.87 | 240.66 | 244.18 | 238.01 |

Compared with ordinary training the frozen schedule saved 36.36 [31.68, 41.26] and 36.48 [29.22, 44.84] millinats per target. It improved rank and accuracy in both scorers. The original joint moment change beat the schedule on loss and rank.

The schedule also beat its reversal. Against a constant multiplier of 1.072656, the savings fell to 3.26 [−3.43, 10.26] and 3.29 [−3.89, 10.32]. The timing criterion required both comparisons to pass, so it failed. The multipliers have the same geometric mean across these controls. Total displacement can still differ as gradients evolve.

The isolated training mix used 4,096 news, bill and paper windows. All arms evaluated the same 1,024 previously examined PNNL reports. The paired bootstrap resampled six starts and four orders shared with the intervention experiment and reports 50,000 times, with adjustment across 48 tests. The study reused verified matched controls and spent 837 L4 seconds on 24 additional jobs. It tests early training and does not establish a lasting advantage or a radial-specific gain.

[Scores](scores.csv) · [Comparisons](tests.csv) · [Title groups](cluster.csv) · [Exclusions](short-overlap.csv) · [Independent verification](independent.log)

## Data credits and scope

We used 1,536 training windows each from [Reuters-21578, Distribution 1.0](https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.html) (Reuters Ltd. and Carnegie Group, ApteMod training articles) and [BillSum](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f) (Kornilova and Eidelman), plus 1,024 windows of 2025 ACL and EMNLP abstracts by the respective authors from the [ACL Anthology](https://github.com/acl-org/acl-anthology/tree/210a43ee64016b45011ce2e965c1751ca7b20ed1/data/xml) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We normalized whitespace, tokenized and cropped text. A separate 512 Reuters and 512 BillSum windows supplied calibration. Short passages recur between fitting and calibration.

We evaluated on 1,024 Pacific Northwest National Laboratory report descriptions from [U.S. Department of Energy OSTI](https://www.osti.gov/). These reports came from one laboratory. Training and calibration excluded this panel, which earlier experiments had examined. The two 128-update studies share controls and evaluation reports. They do not constitute two independent replications.

[Step multipliers](schedule.csv) · [Earlier intervention](../step-transfer/RESULTS.md)
