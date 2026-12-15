# Does a learned bend belong to a particular layer?

A simple piecewise linear function can bend a query before it meets a key. We asked whether the learned weights that combine those bends work especially well at their original depth. Borrowing weights from another layer can break two things at once. It changes the depth they came from and it breaks their pairing with particular input coordinates. Shuffling within a layer breaks the pairing while keeping the depth.

## The cost of moving weights

On BillSum, with random perpendicular features in the first layer, both changes made predictions slightly worse. The direct difference was tiny and uncertain.

| Training intervention | Perplexity | Extra loss vs unchanged playback, millinats per token | Adjusted interval |
|---|---:|---:|---:|
| Unchanged playback | 17.1194 | 0 | — |
| Borrow from layer two | 17.1337 | +0.835 | +0.297 to +1.474 |
| Shuffle inside layer one | 17.1336 | +0.827 | +0.255 to +1.494 |

Borrowing minus shuffling was +0.007 [−0.475, +0.533]. Only seven of 16 starts gave the borrowing penalty the larger value. Across four samples, two layers and two feature orientations, **zero of 16** direct comparisons established an extra cost of crossing layers. All depth interactions were unresolved. The intervals allow differences in either direction.

![Cross-layer and within-layer comparisons](layer-placement.png)

On Reuters and BillSum, the first-layer shuffle hurt in all four sample and orientation combinations. Borrowing in layer one hurt in both BillSum combinations. Neither pattern cleared the rule on the two external samples. No second-layer penalty cleared it. The direct depth tests are necessary before attributing a special role to layer one.

## What if we put the original weights back?

After inspecting the main results we asked a different question. We froze each trained replacement model, changed only its readouts back to the original recorded values and scored it again. **Loss rose in all 32 comparisons.** Thirty cleared the exploratory rule, 15 of 16 on familiar sources and 15 of 16 on external sources. The two unresolved cases were the second-layer BillSum diagonal swap and Kubernetes perpendicular shuffle. None of 16 direct comparisons distinguished the two kinds of restoration cost.

![Cost of restoring the original readouts in the adapted model](layer-restore.png)

For the BillSum borrowing example above, restoring the original weights raised loss by another 1.640 [0.707, 2.893] millinats per token. The rest of the network appears to have adapted to the replacement. We did not measure the reverse preference in a model trained with unchanged playback using the identical replacement matrices. An unconditional preference for those matrices remains possible. These are small effects on previously examined samples. They establish neither a new pretraining advantage nor a need for routed experts.

[Exploratory tests](restore.csv) use the same paired sampling and sign rule below with a separate 48-test adjustment. The S and R rows report restored minus assigned loss. The difference rows subtract the shuffle cost from the swap cost. The samples and starts overlap across tests. The 32 comparisons are not independent replications.

## Did matching work?

All 65,536 scaled training steps matched on the calibration batch within 4.4 × 10⁻⁸ in relative energy. Across 512 additional checks, the second batch retained 91.6–107.5% of the original energy for swaps and 94.4–104.1% for shuffles. The average directions at the final step were close to perpendicular to the originals.

![Calibration and angle checks](layer-response.png)

Run `python3 check_table.py` to reconstruct the reported point contrasts from the aggregate losses and check the energy bounds. This does not regenerate the resampled intervals. The identity run reproduced the unchanged playback trajectory including the optimizer. The original joint, playback and zero controls reproduced their earlier runs. The 25 GPU jobs used 1,729 allocated GPU seconds.

## What exactly moved?

Inside each of two decoder layers, take two query coordinates at a time. Project them onto a pair of fixed perpendicular lines, then take the absolute values. The resulting feature pair b changes the query through a learned two-by-two matrix W. Call W the readout. The final vocabulary predictor is a different matrix and never moves between layers in this experiment.

We trained a full model U and recorded its two sets of readouts at every update. A second model G received the recorded weights in sequence. We blocked the extra derivative back into the query through the absolute values. The remaining weights still learned from the predictions. This follows the [gradient playback test](../gradient-coupling/).

For a replacement run we edited just one layer’s readout after **each** optimizer update. In the swap S we copied W from the corresponding plane of the other layer at the same time. In the shuffle R we shifted the readouts one plane cyclically within each head of the receiving layer. The feature directions, positions, keys and values were never exchanged. The rest of the model could adapt. The shuffle is a specific control for losing the original correspondence. It does not cover every possible within-layer permutation.

## Matching energy

A readout with small entries can still have a large effect if its preferred inputs occur often. We matched what the readout produced on the receiving layer’s inputs. For the original W and proposed replacement V, compute

    u = mean ‖Wb‖²      v = mean ‖Vb‖²      a = √(u/v).

The means sum the squared changes over planes and average over positions in a fixed training batch. Use aV in place of W. For positive u and v the multiplier is the unique positive solution of a²v = u. For speed, we compute energy from the matrix of average feature products. For each row (r,s) and features (x,y), the mean square of rx + sy equals r² mean(x²) + 2rs mean(xy) + s² mean(y²).

We used the first training batch at each update, with the original recorded readouts temporarily installed. We then applied the replacement to the selected layer. An edit in layer one can change what reaches layer two. Such downstream effects are part of this intervention. Matching overall query energy does not match the change at each token, the attention distribution or the final logits.

## Why check another batch?

Let u′ and v′ be the two energies measured on the same second batch before any scaling. Keeping the original multiplier gives

    a²v′ − u′ = a²(v′ − v) − (u′ − u).

If the two energy changes have absolute values at most d and e respectively for the replacement and original, the mismatch is at most a²d + e. For example, u = 4 and v = 1 give a = 2. If v′ = 1.1 and u′ = 4, the scaled energy is 4.4, already 10% high. We tested the original scale on batch 97 at updates 8, 32, 128 and 512. This batch eventually participates in training. It never sets the multiplier.

Two equal-length responses can still point in different directions. The squared distance is twice the squared length times one minus the cosine. At a right angle two unit vectors are √2 apart. [Try the geometry](https://www.raulv.dev/KAM/results.html#layer-placement) · [Five Lean statements](Placement.lean) · [Axiom audit](Placement.log). Lean 4.23.0 checked energy scaling, uniqueness, the distance identity, the drift identity and its bound. They do not prove a prediction advantage.

## How to read the scores

We compared 16 paired starts under each of two orientations. O uses random perpendicular lines, P uses diagonal lines. Each two-block, 96-channel model trained for 512 updates on four passes over 4,096 Reuters and BillSum windows, 2,457,600 next-token exposures. Each evaluation window has 150 targets. All evaluation sources were previously examined.

- Z is the zero correction and reproduces dot. U is ordinary joint training. G is unchanged playback. The identity control renormalizes each readout against itself and must reproduce G exactly.
- S1 and S2 replace one layer with a matched readout from the other layer. R1 and R2 use the matched cyclic shuffle. X1 and X2 copy across layers without matching.
- A trailing 0 disables both corrections when scoring. A trailing t puts both original recorded readouts back for scoring. This does not undo learning. For instance, S10 means the first layer received the swap throughout training, then both were switched off.
- Positive A−B means A incurred greater loss. The depth contrasts subtract the layer-two effect from the layer-one effect. We required both S−G and S−R positive to claim excess cross-layer cost. A depth claim also required the direct interaction. A broad claim required both orientations on both samples in the relevant domain pair.

At the endpoint we drew 100,000 paired bootstrap replicates per sample over starts and data groups independently. The 512 Reuters and 512 BillSum windows were individual units. Europe PMC had 256 windows in six journals, Kubernetes 100 windows in 82 groups. We required a two-sided percentile interval excluding zero with Bonferroni adjustment over 144 contrasts and agreement in at least 13 of 16 starts. Six journals and extreme percentiles limit precision.

[Perplexity, accuracy, confidence and Brier scores](means.csv) · [Paired tests](gates.csv) · [Calibration and direction](energy.csv) · [Chart code](chart.py). In the energy table the calibration maximum and scale summaries include every update through the indicated step. The second-batch entries use only the indicated step.
