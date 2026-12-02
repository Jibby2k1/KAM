# TinyStories key-transform crossover and compiler benchmark

The original matched fits showed a small next-byte loss gain for key-only shaping on held TinyStories. Two follow-ups measure what the trained weights rely on and whether automatic fusion can recover training time. [Original matched fit and held scores](../tinystories_norm_restored_qk/README.md)

## Read-time crossover on 256 development stories

| Fitted weights | Read-time keys | NLL, nats per byte |
| --- | --- | ---: |
| Identity A | Unchanged | 0.89546 |
| Identity B | Norm-restored SiLU | 0.95793 |
| Key-trained C | Unchanged | 0.98236 |
| Key-trained D | Norm-restored SiLU | 0.89611 |

Adding the key transform at identity-trained weights increases loss by **0.06246 [0.05953, 0.06527]**. Removing it at key-trained weights increases loss by **0.08624 [0.08275, 0.08973]**. The train-by-read interaction is **0.14871 [0.14354, 0.15374]**. The two intact systems differ by **−0.00065 [−0.00311, +0.00182]** for identity loss minus key-trained loss on this reused development partition. The intervals condition on the three fixed training seeds.

Single-layer removal raises loss by **0.05785**, **0.00945** and **0.01032** in layers zero, one and two. It has the same sign for all three seeds at each layer. Single-layer effects measure the intervention while keeping the other trained key maps active. HiPerGator L4 job **53760095** completes in **12 seconds** with all six original development endpoints and repeats exact. [Crossover design](crossover/PROTOCOL.md) · [Aggregate and interval estimates](crossover/aggregate.json)

## Generated compiler benchmark

On matched generated optimizer input tapes, the compiler-fused key transform reduces median paired warm host time by **6.33%** across five L4 timing blocks. It changes **145/6,291,456** forward BF16 words and **265/6,291,456** input-gradient words over eight full-size carriers. The eight-step optimizer trial changes both loss bits and final weight bits. The exact candidate gate fails. The first compiled forward/backward adds **7.98 seconds**, yielding an optimistic **54.86 s** at 4,883 steps versus **50.19 s** eager. These are timing projections from resident generated batches and the first distinct compilation, with no fit data involved. HiPerGator L4 job **53760226** completes in **22 seconds**. [Compiler fidelity and timing protocol](compiler/PROTOCOL.md) · [Aggregate including raw mismatch counts](compiler/aggregate.json)

Run `shasum -a 256 -c SHA256SUMS` and `python3.11 -B verify_aggregate.py` to check both receipts, absolute-loss contrasts, and registered compiler decision. Per-story loss arrays and model checkpoints stay in cluster custody.
