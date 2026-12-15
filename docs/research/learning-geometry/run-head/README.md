# One small specialist and a bound on the price of using it

After a space, let a count model predict the probability r of another space. Give the neural decoder the remaining probability 1−r, divided among the other tokens in their original proportions. Everywhere else use the decoder unchanged. This is a division by outcome with a fixed rule. A learned router choosing among neural experts would be a different experiment.

For a repeat the cost is −log r. Otherwise, if the original decoder put probability p on a space, the change in loss is

    log(1−p) − log(1−r) ≤ −log(1−r).

The correction helps an individual nonrepeat exactly when p exceeds r. We can bound the cost without having saved every neural probability. [Lean proof](RunHead.lean) · [Axiom audit](RunHead.log)

We use run length and the token before the run. For a length with s repeats in m cases let g = (s+0.5)/(m+1). For the more specific cell with c repeats in n cases use r = (c+0.5+4g)/(n+5). All evaluation counts come from training. For training scores we exclude each window's fold from the counts, using eight folds. The neural model has seen the training windows.

## How tight does the bound need to be?

For end-to-end dot attention, the original training loss was 3.40377 nats per target. After [targeted removal](../formatting-loss/) the full-stream loss was 4.34132. The estimated upper bound with the specialist is 3.36742. All 16 starts favor the repair over the original objective even at the bound. This is a training-fit comparison.

On abstracts the conservative saving is 6.09 [0.61, 13.62] millinats per target. On Kubernetes it is 12.99 [−4.22, 29.03]. We resampled paired starts and six journals or 82 Kubernetes groups with 50,000 draws and a 16-comparison adjustment. Both panels were opened earlier and neither contains repeat targets. The theorem is exact in real arithmetic. These estimates use archived floating-point losses and are not direct measurements of repaired perplexity. An independent implementation checked 4,452 window costs to within 1e-11 nats and 32 normalization fixtures.

[Training estimates](train.csv) · [Panel estimates](bounds.csv) · [Count rule](gate.py)
