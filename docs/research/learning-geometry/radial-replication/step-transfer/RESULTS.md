# The early prediction gain survived a change of training data

We trained on 4,096 windows from Reuters news, BillSum and ACL papers. At the end of update 32 we multiplied Adam’s average gradient by 0.14 and its squared-gradient average by 0.0196 once. We measured calibrated predictions at update 128 on 1,024 PNNL reports.

| Scorer | Ordinary perplexity | Both averages | First only | Second only | Ordinary → both top-one |
|---|---:|---:|---:|---:|---:|
| Dot | 249.00 | 238.43 | 255.54 | 236.79 | 11.21% → 11.50% |
| Radial | 248.78 | 238.01 | 254.95 | 237.17 | 11.27% → 11.56% |

Both scorers passed the loss and log rank test, with accuracy gains as well. Dot saved 43.41 [38.25, 51.48] millinats per token. Radial saved 44.26 [36.66, 51.61]. All 24 paired fits per scorer reduced loss. Rescaling only the first average caused harm. Rescaling only the second also helped and beat joint rescaling on loss and log rank for dot. Its advantage over joint rescaling was unresolved for radial.

Training, calibration and evaluation sources changed together with starts and orders relative to the RFC experiment. The corpora were previously opened. We isolated this training mix because several sources previously served in other evaluations. PNNL remained outside this training and calibration split. No exact 32-token overlap survived screening. Three PNNL reports shared 16-token sequences with training or calibration. Excluding them changed each primary NLL saving by under 0.01 millinats. Grouping into 1,009 title families also preserved the conclusion. Short phrases recur between training and calibration.

We used 50,000 paired draws over six starts, four orders and reports, adjusting 36 comparisons. The 24 jobs used 827 L4 seconds. This test concerns early prediction only. It does not establish a lasting improvement or an advantage of radial attention.

[Scores](scores.csv) · [Effects](tests.csv) · [Title groups](cluster.csv) · [Overlap check](short-overlap.csv) · [Independent verification](independent.log)

## Data credits and scope

We used 1,536 training windows each from [Reuters-21578, Distribution 1.0](https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.html) (Reuters Ltd. and Carnegie Group, ApteMod training articles) and [BillSum](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f) (Kornilova and Eidelman), plus 1,024 windows of 2025 ACL and EMNLP abstracts by the respective authors from the [ACL Anthology](https://github.com/acl-org/acl-anthology/tree/210a43ee64016b45011ce2e965c1751ca7b20ed1/data/xml) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We normalized whitespace, tokenized and cropped text. A separate 512 Reuters and 512 BillSum windows supplied calibration. Short passages recur between fitting and calibration.

We evaluated on 1,024 Pacific Northwest National Laboratory report descriptions from [U.S. Department of Energy OSTI](https://www.osti.gov/). These reports came from one laboratory. Training and calibration excluded this panel, which earlier experiments had examined. The two 128-update studies share controls and evaluation reports. They do not constitute two independent replications.
