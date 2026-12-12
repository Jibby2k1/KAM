# A decoder can improve accuracy by counting the bits

The [four-pattern result](../conditional/README.md) was strong when the reader received an array of named records. Does the same training intervention teach a causal decoder to find a value in a sequence? **Neither decoder solved a single held query across all 16 assignments.** In a subsequent diagnostic we found that both chose the majority on every untied assignment after independent-target training.

![Answers to each question with each of the 16 assignments](responses.png)

Look at the row 0001. The first three records are off and the last one is on. The fourth answer should be 1. Both decoders answered 0 for every name. The colored cells in the middle six rows show position preferences when the bits tie. The aggregate pattern describes predictions. It does not identify an internal counting circuit.

## Test

We reused the same opened synthetic names and training rows, serializing each record into five letters, a separator, a bit and a terminator. A marker and the requested name followed the records. The decoder saw 38 tokens and chose between two digit logits. The two causal blocks had three heads and width 96. Each fit used 1,024 batches of 64, with paired initialization and example order. This is supervised binary training. The data and architecture differ from ordinary language pretraining.

The two training conditions use four equally likely patterns per ordered list and query. In one the partner is always opposite the target. In the other, the partner copies an unrelated bit, leaving the target statistically independent of its distractors for a fixed question. The condition still allows shortcuts when the question is ignored.

| Model and partner rule | Training accuracy | Held accuracy | Held binary loss, nats | All 16 correct |
|---|---:|---:|---:|---:|
| Dot, opposite | 50.00% | 50.00% | .695 | 0% |
| Dot, independent target | 97.76% | 68.71% | 2.094 | 0% |
| Radial, opposite | 50.00% | 49.99% | .695 | 0% |
| Radial, independent target | 98.33% | 69.62% | 2.043 | 0% |
| Majority, tied rows given half credit | — | 68.75% | — | 0% |

Each fit was evaluated on 512 questions, each with all 16 assignments, spanning 32 held families. Nine starts repeated the same questions per condition. Each paired gain on complete success was zero, so crossed bootstrap intervals were degenerate at zero. This does not give a population upper bound. Neither architecture passed the [decision rule](PLAN.md). Opposite-pair training also failed to fit its own data.

![Performance over training](sequence.png)

## Why 68.75% is easy to reach

There are two unanimous assignments, eight with a three-to-one majority and six ties. A majority guess with random tie-breaking has expected accuracy (2 + 8 × 3/4 + 6 × 1/2) / 16 = 11/16. With independent-target training, every one of 46,080 untied answers per architecture agreed with that guess. Accuracy on ties was 49.88% for dot and 52.33% for radial. A table using only the four digits could already reach 87.5% on those training rows. This post hoc diagnostic was computed after observing the accuracy.

The loss matters too. Both models grew more confident without a comparable gain in held accuracy. On a fixed subset of 1,024 familiar training questions, dot answered 97.37% of the four familiar assignments correctly but only 56.34% of the twelve remaining ones. Radial scored 98.16% and 54.49%. Even familiar names did not guarantee reliable use of a changed value.

Removing a correlation helped the parsed readers but was insufficient in this sequence setup. The readers also differ in parameterization, objective implementation, optimizer schedule and inputs. The comparison cannot isolate parsing as the cause or establish that longer training would fail.

## Reproduce

[Protocol](PLAN.md) · [Metrics](audit.log) · [Familiar questions](fit.log) · [Majority audit](majority.log). The 18 single-GPU jobs used 308 L4 seconds. Initial parameter hashes, initial evaluation logits and batch indices matched. Training traces were finite.

Run `python3 build.py` to regenerate the arrays. Run `python3 train.py SEED CELL` on a CUDA GPU with deterministic cuBLAS workspace configuration, using each seed 1610 through 1618 and cell 0 for dot or 2 for radial. Save outputs and stdout in receipts with log names slurm-run_0.out through slurm-run_17.out in that order. Run analyze.py, generalize.py, majority.py and heat.py sequentially. The included aggregates reproduce the figures with plot.py and heatplot.py. The dataset generator imports the prior transfer design through control.py and fresh.py.
