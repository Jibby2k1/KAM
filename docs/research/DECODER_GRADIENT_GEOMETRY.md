# Why copy-miss predictions drift during training

A conserving reader changes probabilities only for tokens present in its copy support. A copy miss gives the same direct training gradient as ordinary language modeling. When the decoder learns from copy hits too, their different gradients move shared weights and can change predictions on future misses. In a 32-step matched pilot, the conserving model's native miss loss rose **86.0–93.5 millinats per token** compared with a concurrently trained native-only decoder. The reader still preserved the miss probabilities of its own current decoder exactly.

![The measured copy-miss harm closely follows the one-step geometric prediction. Projecting away a guard direction only partly reduces the drift. A separate head shows a small gain over a frozen head.](../demo/decoder-gradient-interference.png)

## Predict the effect of one optimizer step

At the same checkpoint, let $u_\mathrm{copy}$ and $u_\mathrm{native}$ be the actual parameter displacements from one AdamW step under the two losses. Let $M$ be mean native log loss on the monitor's copy misses. Expanding both moves from the same initial weights $\theta$ gives

$$
M(\theta+u_\mathrm{copy})-M(\theta+u_\mathrm{native})
\approx \left\langle \nabla M(\theta),\,u_\mathrm{copy}-u_\mathrm{native}\right\rangle .
$$

The inner product measures the component of the update difference that moves uphill on the miss loss. It uses displacements after AdamW's moments, clipping and scaling. The calculation uses the monitor gradient and predicts the effect of a specified intervention on that monitor. It is a local sensitivity measurement.

On four reset batches per seed, the derivative predicts the correct sign **12/12** times at quarter scale. Mean absolute error by seed is **0.001–0.005 millinats per token**, compared with **0.659–0.756** when the contrast's signs are randomized at equal norm. The full-step effect raises miss loss by **2.64–3.00 millinats per token** on average by seed. Sign-randomized displacements have measured mean effects smaller than **0.010 millinats per token** in absolute value.

## Remove a direction or separate the learning signals

**Guard projection.** Estimate the miss-loss gradient $g$ on eight guard hosts disjoint from the 16 monitor hosts and from the current updates. Let $d=u_\mathrm{copy}-u_\mathrm{native}$. Replace $d$ by $d-\max(\langle g,d\rangle,0)g/\langle g,g\rangle$. Its first-order score against the guard becomes $\min(\langle g,d\rangle,0)$. This exact identity applies to that guard at the current checkpoint. Over 32 steps, the projection lowers monitor miss loss by **4.9–7.4 millinats** versus plain conserving and **4.7–7.6** versus an equal-dose sign-randomized adjustment. It leaves **80.8–88.4 millinats** of excess miss loss, above the 10-millinat advancement threshold. [Lean projection proof](GuardProjection.lean)

**Separated gradients.** Use ordinary next-token loss for the decoder update and conserving loss for the retrieval head. If the decoder executes the same deterministic transition on the same batches as native-only training, equal initial states imply equal states after every step by induction. HPG verified equality of decoder tensors and AdamW moments at every step for 128 updates, with identical native miss loss at all recorded ages across three seeds. The trained head gains **0.475, 0.554 and 0.494 millinats** over the frozen geometry head and **5.09, 5.09 and 6.03** over training with rotated feature assignments. The rule required at least **0.5** over both controls in all three seeds. It passes in one seed. Full joint training lowers overall active loss further and adds **91.9–95.7 millinats** on native misses. [Lean trajectory proof](DecoupledTraining.lean) · [Axiom audit](decoder-gradient-lean.txt)

The three studies use previously seen FineWeb-Edu text, 1,972 monitor targets per seed including 599 copy misses, and three paired conditional checkpoints. Each 128-step arm sees 124,154 matched training targets per seed. RTX runs **55261803** and **55262225** and Turin L4 run **55261804** all completed on UF DSI. The evidence establishes a shared-decoder failure mechanism and verifies a way to protect the native training path. The magnitude of useful head learning on a new source remains open. [Paired decisions and trajectories](DECODER_GRADIENT_RESULTS.json)
