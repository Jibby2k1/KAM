# Exclusive evidence ranking at matched arity

For the original evidence sets A and B, compare every row in A\B with every row in B\A at both question endpoints. Both strict directions require all 2pq signed comparisons to succeed, where p and q are the sizes of the exclusive sets. The mean directed fraction reports partial success. Under independently uniform endpoint orders, each choice of p positions among p+q is equally probable. Only one arrangement separates the sets in the required direction, giving a probability of 1 / choose(p+q,p)² for both. The measured cohort means of this mathematical chance control are 22.59% for FinQA and 9.55% for ContractNLI. [Frozen post hoc analysis](stage-v1/PROSPECTIVE_E440.md)

The analysis uses the original archived scores from rank 16 and the tuned hybrid. It independently recovers all historical strict counts. For cross-task standardization, only the 1×1 and 2×2 shapes have at least five twins in both tasks. Give them weights 14/24 and 10/24 from the smaller observed counts. Each region or seed resample uses the fixed shared weights and preserves the whole original report cluster or unordered hypothesis-pair cluster.

| Rank 16 minus hybrid | FinQA official test | Held ContractNLI |
| --- | ---: | ---: |
| Strict, all original twins | −10.42 [−15.76, −5.22] pp | +23.44 [8.15, 38.46] pp |
| Mean directed fraction, all original twins | −5.93 [−8.51, −3.34] pp | +9.76 [3.95, 15.43] pp |
| Strict, weighted common shapes | −9.28 [−17.11, −2.01] pp | +27.50 [4.23, 51.21] pp |
| Mean directed fraction, weighted common shapes | −6.39 [−9.35, −3.51] pp | +12.60 [1.15, 23.79] pp |

The standardized difference between the two ranker effects is **36.78 [11.99, 61.44] points** for whole-twin strict and **19.00 [7.10, 30.49]** for the directed fraction. The original ContractNLI document-cluster sensitivity also keeps both intervals above zero. The ContractNLI query-blind score records precisely 50% directed comparisons, 0% raw ties and zero full strict twins. Both task-specific directions remain visible with the same exclusive-set sizes and partial credit. Label construction, candidate contents, training and remaining domain differences are uncontrolled in this post hoc comparison. The Full FinQA row stays descriptive because of repeated report families. [Aggregate and exact resampling results](native-matched-arity.safe.json)

Run `python3.11 -B fixture_e440.py` in the source stage to check independent order enumeration, shared-score symmetry, the minimum–maximum cutoff and paired cluster draws. The owner diagnostic verifies the original E430 and E431 grade stages and fixed binary score pins before joining original evidence and grouping files. It opens no FinQA answer or arithmetic program data. It writes only aggregate metrics. See `python3.11 -B audit_e440.py --help` for the original owner paths and [FinQA grading replay](../finqa_official_split_sensitivity/README.md) and [ContractNLI grading replay](../contractnli_fixed_inventory_ranking/grader-v1/README.md) for antecedent custody.
