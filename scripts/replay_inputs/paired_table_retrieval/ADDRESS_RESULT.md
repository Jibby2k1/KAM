# The failure appears before transfer to unseen field pairs

The fixed models remained near chance on a fixed sample of exact training examples and on fresh layouts using their original field combinations. Directing a frozen read to the correct value substantially helped one identity-KAM seed, but hurt another. Gold addressing alone did not provide a reproducible rescue.

![Per-seed changes when forcing the gold address versus forcing a matched wrong address](../../../docs/demo/media/table-forced-address.png)

## Training-tape and fresh-layout replay

In the development follow-up, score 512 fixed tape episodes and 512 newly generated layouts from the training conjunction role per seed. Every tape episode is an exact replay of the model's fit input in both worlds. The fresh generator uses the same conjunction families and produces no exact physical input matches against any of the three fit tapes. All six final models have NLL close to log 2 on both panels, and accuracy ranges from **49.25% to 51.86%** on the tapes and **49.84% to 51.37%** on fresh layouts. This is consistent with failure to learn an effective answer rule even in the original role, rather than a large tape advantage disappearing only on new conjunctions.

## What happens if the answer address is supplied?

On the same fresh in-role examples, force the last query token's read in one block to contain the projected value vector at the correct table record. Keep the frozen network, every other output position, and all remaining inputs fixed. Compare with the exact same operation using a matched wrong address. Test both blocks and two blend coefficients. This intervention supplies a value to an existing frozen reader and deliberately changes its attention distribution.

At full forcing in block 1, identity KAM's gold-versus-sham accuracy contrast is **+17.68 [−84.08, +119.43] percentage points** over the three fits, with seed contrasts of **+60.45, +13.77, and −21.19**. The first seed reaches **92.87%** with the gold address and **32.42%** with the sham. Its positive margin contrast does not survive all three seeds. The reported paired Student intervals are unbounded and can extend beyond the feasible range for a percentage-point difference.

No model has a consistently positive gold-versus-sham gain across all three seeds in either full-dose block. For example, forcing the second-block read in contextual Q/K KAM makes gold selection worse than sham by **−19.43 points**, with seed effects **−3.32, −12.40, −42.58**. Its interval spans zero. The figure shows seed points and the arithmetic mean, so the heterogeneity is visible. This is evidence that some fitted readers can use the correct content under the intervention and that others use it poorly. It does not identify absent addressing as the sole reason for the learning failure.

The diagnostic was locked after seeing near-chance validation loss and before collecting the primary held results. [Protocol](ROUTE_DIAGNOSTIC.md) · [Aggregate receipts](oracle-summary.safe.json) · [Primary held results](RESULT.md)

HiPerGator tasks **54305902_0–2** finished in 9, 8 and 9 seconds under uf-dsi, without new Bala reservations. The zero-dose synthetic fixture replays the original outputs in both blocks. [Runner](oracle_read.py) · [Figure source](plot_oracle.py)
