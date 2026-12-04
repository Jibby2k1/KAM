# Paired basis construction and the native three-view loss pass commissioning

HiPerGator job **54257029** completed on one Joel Harley RTX PRO 6000 in 36 seconds. The generated-only run built all four registered bases in the top-four odd route. The paired and shuffled cross-moments both have rank 64 and the marginal covariance passes the boundary-gap check. The independent generated optimizer case gives finite, nonzero coefficient gradients and changes represented up weights and vocabulary logits in every arm. The untouched model parameters and other route operands stay fixed. [Exact aggregate](check-54257029.safe.json) · [Generated design](ROLE_COMMISSION.md)

| Basis | Coefficient-gradient norm | Changed BF16 up-weight words |
| --- | ---: | ---: |
| Parent | 1.6698 | 244,060 |
| Paired | 3.7346 | 241,450 |
| Marginal | 3.3236 | 242,146 |
| Shuffled pairing | 3.8215 | 241,443 |

The three-token zero-update answer logits agree word for word with the original route. Changing a later offered-answer token preserves the earlier readout words exactly. A separate width-8192 generated backward pass returns nonzero value-write covectors with the full causal layout. Peak allocated GPU memory was **32.95 GiB**. The aggregate SHA-256 is **7b1e469db551ede9749a1562a1577309fdd36fde09f5f655b88ffb6a06f681de**. The run verifies implementation and instrumentation. It has no natural task labels, head-selection result or validation score. [Natural training protocol](TRAINING_PROTOCOL.md)
