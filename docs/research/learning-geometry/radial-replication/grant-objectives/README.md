# Does radial attention transfer to grant writing?

A two-token count model led on 1,024 fresh grant objectives with perplexity 120.94. With early count guidance, radial attention beat matched dot attention in all nine starts on loss and rank, lowering calibrated perplexity from 145.14 to 143.11. The ordinary-training comparison remained inconclusive.

| Model | Raw perplexity | Calibrated perplexity | Top one | Mean reciprocal rank |
|---|---:|---:|---:|---:|
| Two-token counts | 120.94 | — | 18.16% | 0.2800 |
| Ordinary dot | 151.12 | 147.44 | 13.97% | 0.2307 |
| Ordinary radial | 150.13 | 146.43 | 14.01% | 0.2313 |
| Count-guided dot | 148.17 | 145.14 | 13.94% | 0.2308 |
| Count-guided radial | 146.00 | 143.11 | 14.09% | 0.2325 |

The standalone reference predicts from up to two preceding tokens. The guidance used by neural models is different. During the first half of training it replaces 10% of each target with a distribution estimated from the immediately preceding token on other training folds. The neural predictors run alone at evaluation. The standalone reference used no temperature adjustment. An independent CPU implementation reproduced its loss, rank, accuracy and reciprocal rank on every objective.

![Loss and rank over seven checkpoints](split.png)

## What transferred?

**Ordinary training was the primary test.** Radial saved 6.92 millinats per target [−1.66, 15.89] and reduced log rank by 0.00266 [−0.00231, 0.00777]. Six starts favored radial on loss and seven on rank. Removing any single funding call preserved both average directions. The uncertainty across paired starts and calls still includes a reversal. The [ordinary meeting result](../teacher-removal/README.md) therefore remains specific to the panels where it passed.

**With guidance**, radial saved 14.09 millinats [6.15, 22.79] and reduced log rank by 0.00791 [0.00285, 0.01394]. Each effect held across all nine starts and every single call deletion. Guidance also improved both metrics within each architecture. Comparing the two significance decisions alone cannot establish that guidance helps radial more.

**Which tokens benefited?** The [choice of competitor list](../fixed-set/README.md) matters here too. With guidance, the within-list saving was +42.28 millinats using dot’s list and −24.58 using radial’s. Equal weighting gives +8.85 within and +5.24 outside. These descriptive terms do not identify a retrieval circuit.

The count reference leads even after neural calibration. The comparison uses the same limited training text. It does not match memory, parameter counts or inference costs across neural and count models. This evidence supports a conditional improvement over matched dot attention at this scale. It leaves open whether radial adds useful information beyond local counts.

## What was held out?

We used the [European Commission’s CORDIS H2020 catalogue](https://data.europa.eu/data/datasets/cordish2020projects?locale=en), specifically the [project and organization export](https://cordis.europa.eu/data/cordis-h2020projects-csv.zip). See the [reuse notice](https://cordis.europa.eu/about/legal/en). We normalized the objective field and took one central window per funded project. A pilot assessed availability without decoder scoring. Selection used salted project ID order, distinct project and coordinator keys, and a maximum of 16 projects per call. The roster excludes project IDs and coordinator IDs or normalized names from 1,792 previously studied retrospective reports. This task asks about language in funded project descriptions. It does not predict funding decisions.

After near-duplicate screening we compared all 122,880 unique 32-token spans against 17,721,947 reference occurrences, including complete prior reports, training windows and earlier evaluations. No exact overlap remained. Related topics, consortium partners, boilerplate, translations and later edits can survive. The language filter is approximate. The same publisher supplied earlier report data. No historical or new-publisher claim follows.

## What was matched?

Each two-layer, width-192 decoder trained on the same data order for 2,048 updates of 4,800 targets. L used ordinary next-token targets throughout. C mixed in 10% cross-fitted previous-token guidance for the first half. All 36 replays matched the original training traces and development records before scoring access. We report 153,600 target positions per model with equal weight per project. Temperature came from the original development split. Lower token ID breaks ties. Perplexity exponentiates mean loss. The count-only reference used the same training windows, two preceding tokens where available and doubled Witten–Bell escape weights. It is a descriptive control.

The [analysis plan](PLAN.md) sets eight simultaneous two-sided intervals with 95% family coverage targeted by Bonferroni. The 200,000 draws resample nine paired starts and 247 funding calls with replacement. A win requires favorable bounds and eight favorable starts on **both** calibrated loss and mean log rank, with the point signs surviving every single call deletion. Only update 2,048 determines the decision. Intervals condition on one batch order. They may miss cross-call dependence. Only aggregate data are released. Full replay requires the archived training and corpus inputs.

[Scores](scores.csv) · [Paired tests](tests.csv) · [Starts](starts.csv) · [Count reference](reference.csv) · [Count verification](count.log) · [Probability split](paired.csv) · [Analysis](aggregate.py)
