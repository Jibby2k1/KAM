# Can a learned SiLU head retain a verified interaction under cue scaling?

The explicit bias-free four-unit SiLU construction realizes the same binding sign for all real cue magnitudes. This experiment checks how much of that property ordinary training recovers on controlled additive inputs. [Construction and assumptions](FORMAL_VERIFICATION.md)

## Matched fit and transfer

Each of five seeds trains on 256 independent magnitude pairs sampled log-uniformly between one-half and two. Every pair supplies all four sign combinations. The gold key is positive for equal signs and negative for opposite signs. The identity and SiLU heads use the same two input coordinates, four hidden units, output bias, 13 parameters, shared initialization and 512 AdamW steps in float64. Each seed sees 256 disjoint evaluation quartets. The shifted conditions rescale their magnitudes while preserving signs.

| Heldout cue magnitudes | Affine complete quartets | Learned SiLU | Explicit SiLU construction |
| --- | ---: | ---: | ---: |
| Same range | 0/1,280 | 1,280/1,280 | 1,280/1,280 |
| Both scaled by 1/8 | 0/1,280 | 0/1,280 | 1,280/1,280 |
| Both scaled by 8 | 0/1,280 | 1,234/1,280 | 1,280/1,280 |
| First cue scaled by 1/32 | 0/1,280 | 10/1,280 | 1,280/1,280 |
| Second cue scaled by 1/32 | 0/1,280 | 9/1,280 | 1,280/1,280 |

Learned SiLU reduced the final training loss to 0.00213–0.00325 nats across seeds. It got every view right in range. All five fits failed every complete quartet when both cues shrank, even though the analytic witness represents the correct decision in that condition.

## Isolate the interaction in the already fitted scores

Replay the same training runs and verify their recorded learning curves. Score 256 additional disjoint quartets per seed. Centering subtracts the zero-input score. Joint sign averaging and centering also suppress terms odd under simultaneous sign inversion. The interaction projection uses

\[
\frac{f(x,y)+f(-x,-y)-f(-x,y)-f(x,-y)}4.
\]

Lean checks that the projection removes additive single-cue functions, preserves a bilinear interaction, and can be folded into one wider hidden layer. The projection uses both cue coordinates and their sign changes. These operations are defined by the synthetic representation.

| Heldout cue magnitudes | Original | Centering | Joint sign averaging and centering | Interaction projection |
| --- | ---: | ---: | ---: | ---: |
| Same range | 1,280 | 1,228 | 1,277 | 1,280 |
| Both scaled by 1/8 | 0 | 1,053 | 1,280 | 1,280 |
| Both scaled by 8 | 1,229 | 1,204 | 1,271 | 1,280 |
| First cue scaled by 1/32 | 9 | 0 | 0 | 1,280 |
| Second cue scaled by 1/32 | 8 | 0 | 15 | 1,280 |

Each cell counts complete quartets out of 1,280. The interaction projection scored all 6,400 quartets correctly using the existing trained weights. Folding the four evaluations into a single 16-unit hidden layer reproduced all score signs, with a maximum absolute float64 score difference of \(4.3\times10^{-14}\). Centering recovered many jointly shrunk cases and recovered few of the imbalanced-cue cases. A natural-text transfer claim depends on finding corresponding cue coordinates at inference.

## Broader training magnitudes

At the same number of training pairs and optimizer steps, a wider log-uniform magnitude range of 1/8 to 8 recovered 428 of 1,280 fresh quartets under joint shrinkage by 1/8, up from zero for the original range. Joint shrinkage by 1/64 yielded zero complete quartets under both conditions. With one cue shrunk by 1/32, wider training recovered 16 or two quartets, depending on the cue. The interaction projection therefore addresses a failure that remained under this particular data augmentation.

[Matched fit outcomes](../../results/general_benchmarks_evidence_loss/silu-magnitude.json) · [Interaction projection replay](../../results/general_benchmarks_evidence_loss/silu-interaction.json) · [Augmentation replay](../../results/general_benchmarks_evidence_loss/silu-augmentation.json) · [Verified projection](SiLUBinding.lean)
