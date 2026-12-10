# Training with the write on and off preserves the fallback

Averaging the write-on and write-off training losses kept the
first-block model within the prespecified fallback margin
against ordinary continuation. It gave no resolved gain with
the write on. The regime misses its joint advancement gate.

| Paired first-block model versus | Gain (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Write on vs no append | −0.00005 | [−0.00140, +0.00141] |
| Write on vs standard first-block append | −0.00008 | [−0.00157, +0.00132] |
| Write on vs paired last-block append | −0.00044 | [−0.00249, +0.00141] |
| Write off vs no append | +0.00065 | [−0.00078, +0.00211] |
| Write off vs standard first-block append, also off | +0.00279 | [−0.00116, +0.00756] |

The fallback criterion permits at most 0.001 bits per byte of
deterioration relative to no append at the lower interval
bound. Only that prespecified test passes. In descriptive
point estimates, enabling the write costs 0.00070 bits per
byte in the paired first-block arm. It helps the standard
first-block arm by 0.00217. Both arms end near ordinary
continuation with the write on.

![Write-on and write-off learning trajectories and preregistered comparisons](../demo/decoder-branch-aware.png)

## Matched training and the branch objective

All arms start from the exact recovered AdamW states and see
the same 2,048 batches and 4,194,304 target bytes within each
seed. The three append arms add 3,072 trainable weights with
zero initial output. Each update averages two forwards over
the same token targets. The standard and no-append controls
duplicate their sole branch. Their mathematical objective
equals ordinary next-token loss. The paired arms average
the two distinct branches. This matches forward-path counts
and exposure, with actual optimizer times of 24.6 to 26.3
seconds per fit on the assigned GPUs.

Lean verifies that a write parameter receives half its
write-on gradient when the write-off branch is independent
of it. Uniform random branch selection has the same mean
gradient and coordinatewise variance equal to one quarter
of the squared gradient difference. The proof also shows
that an improved mean allows the write-off loss to rise
and that jointly scaling the two Adam moment terms affects
the normalized update as a change in epsilon under the
stated rescaling. These identities describe local updates.
They do not determine the training trajectory. A CPU
fixture on the actual decoder reproduces the initial
gradient ratio of one half.
[Lean source](DecoderBranchObjective.lean) · [Axiom audit](DecoderBranchObjective.audit) · [Gradient fixture](decoder-branch-objective-fixture.json)

The 128 fit-audit hosts are new to this experiment series.
The training stream excludes all previous matched adapter
training and warm joint continuation windows. HPG array
55114205 completed the three seeds on university RTX PRO
6000 GPUs. The five contrasts are one 20,000-draw paired
seed-host family and agree under separate aggregation orders.
No new publisher or reserved head swap was scored.
[Aggregate results](decoder-branch-aware-aggregate.json) · [Receiver-component study](DECODER_WARM_RECEIVER_COMPONENTS.md)
