# A trained retrieval shortcut is reversible, but it slows learning

Both models that originally learned to read the wrong row recovered exact lookup after switching to independent labels without resetting their weights. They required more of the new training tape to reach the observed endpoint than a fresh model trained on the same examples.

![Address recovery, unbalanced held outputs, learned polarity, and route strength](../../../docs/demo/media/label-recovery.png)

## Fixed switch and resets

We continue three fixed historical additive-dot readers with a new independently labeled fit-role tape. The 65,536 new layouts share no exact neutralized physical rows with the original fit tape. Each seed's layout tape and its answer-only exposure are shared by four arms: retain all historical weights, reset the address maps, reset the learned value reader, or reset every parameter to the original seed initialization. We reset AdamW in all four arms. At each checkpoint evaluate the previously fixed composition and exhaustive label-assignment panels. The comparison matches new data exposure, and the historical starts have additional prior exposure. This is a follow-up motivated by the main study's development results. [Frozen recovery design](RECOVERY_PROTOCOL.md)

## The route lags the value correction

Both historical shortcut fits begin at **0%** correct address and stay there at the 256-update checkpoint when all their weights are retained. The fresh initialization reaches exact lookup in all three seeds by that checkpoint. At 256 updates, resetting the address gives **100.00%** and **41.75%** correct address for the two former shortcut seeds. Resetting the reader gives **78.91%** and **0.00%**. Neither partial reset consistently matches fresh learning over this interval.

One retained shortcut fit first shows positive value orientation by update 256 while still placing first rank on the wrong row every time. The second remains near zero orientation and loses all paired unbalanced accuracy at that checkpoint before recovering. Thus an improvement in the reader's value direction can precede restoration of the address, with transient periods in which the old answer rule has lost its effect and the new route has yet to form. These statements are about the observed fixed checkpoints.

At update 2,048, retaining all weights, either partial reset, and fresh initialization all reach **100%** correct address and paired answer accuracy in every fitted seed across all five held panels, including nine-record, exhaustive unbalanced, and uniform assignments. The data intervention can reverse the learned shortcut under this recipe. The experiment gives neither an exact time-to-recover nor a convergence theorem, and it does not test natural text. The result makes the practical distinction between preventing a shortcut and unlearning one visible. [Per-seed recovery results](recovery-summary.safe.json)

## Reproduction

The [recovery runner](recovery.py) loads the fixed historical snapshots read-only, checks the earlier tape and supplement's physical nonoverlap, and seals all phases before held scoring. The [figure and receipt verifier](report_recovery.py) checks that untouched historical weights at step zero exactly reproduce the original model. HPG jobs **54308011_0–2** and **54308012_0–2** finished successfully under uf-dsi L4 with no new Bala resources. [Main comparison](RESULT.md)
