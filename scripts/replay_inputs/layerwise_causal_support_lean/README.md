# E557 · Exact support under layer-varying causal masks

Give every original row a fixed index. At layer `ℓ`, a state can enter the next state at row `j` through its own-row carry or through an admitted K/V read from row `i`. A path has exactly one allowed edge per layer. The mask may differ across layers, including across starting depths. It is fixed in each comparison, and ordinary causal masks require every admitted read to satisfy `i ≤ j`.

A deterministic receiving cell gets the optional old local state and one optional old value per original row. The finite indexed interface retains the identities and order of positions. The cell may compute arbitrary deterministic functions of these inputs and fixed metadata. If two inputs agree on all ancestors of an output in this graph, the output is equal. The proof inducts over depth. It covers arbitrary row state types, nonlinearities and position-dependent functions. A perturbation to one source cannot reach an earlier position under a causal mask.

## Edge interventions

Removing a K/V edge and removing the own-row carry turn off distinct inputs. A parallel self K/V read can preserve local information after a carry cut, and a surviving carry can preserve it after a self K/V cut. Neither deletion can create a structural path. At the edited layer only the receiving row's state can change. With the later layers held fixed, any change stays within that receiving row's downstream descendants. This intervention-effect cone starts at the receiver. The original source-edit cone starts at the source.

The carry flag models access to the old own-row state as a whole. It is not a model of an isolated residual addition when the layer still computes Q or another local term from the old state. For the latter case, the `cell_replacement_locality` theorem allows a different receiving cell at the edited site while its query and admitted K/V inputs stay available. The downstream locality proof applies even then. A joint intervention may add several receiving rows to the initiating change set. Other heads, skip paths or cross-row operations need to appear explicitly in the declared graph before using absence of paths as a guarantee.

## Sharp witness with genuine uniform attention

Use equal finite logits on all keys permitted to the receiving row, a scalar identity value, and an additive local residual of weight one where allowed. Constant scalar query and key maps can realize a common nonzero dot product. Lean checks the actual exponential softmax coefficient `1/d` for `d>0` admitted keys. The selected empty-bank convention contributes zero. The edge coefficient is the sum of the local and attention coefficients when both channels are present.

Starting with a unit pulse at the source and zero everywhere else, each layer sums nonnegative edge contributions. All admitted weights are positive. The sink differs from the zero control exactly when a path exists. This makes the general no-path result sharp for the permitted model class. A particular model can have inert or canceling paths. The fixture gives two real routes whose contributions cancel under a signed deterministic cell. The theorem certifies exact arithmetic and does not account for finite-precision rounding.

## Checked examples

| Intervention | Exact generated sink response |
|---|---:|
| Row 2 reads source row 0 and relay row 1 after layer 0 carried the pulse from 0 to 1 | 1 |
| Cut the final direct `0→2` read while preserving the two-hop relay | 1 |
| Also cut the final `1→2` relay read | 0 |
| Drop an admitted zero-valued key from a two-key uniform bank | `1/2 → 1` |
| Self K/V and carry present, either one removed, both removed | `2 → 1 → 0` |

The two-hop path and positive response after the actual direct cut are checked in Lean. The renormalization example shows why monotone structural support does not imply monotone response magnitude, even for uniform attention. The independent `Fraction` fixture enumerates complete paths and compares their exact weight sums with direct recurrence. It covers 1,216 tapes, 21,024 source-to-sink checks, 12,399 off-path equalities under nonlinear updates, and 27,052 carry/key cut locality checks.

E543 proves equality for causal donor prefixes and demonstrates first-layer cue invariance. E044 proves exact compaction with preserved positions and a fixed retained predicate. E557 tracks individual layer-varying source-to-sink paths and single-site edit locality in the same original coordinate system. [E543 causal donor prefix](../causal_donor_prefix_lean/README.md) · [E044 causal compaction](../causal_visible_compaction_lean/README.md)

## Replay

Use Lean 4.23.0, built Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11. All 25 theorem declarations compile with warnings treated as errors. The axiom replay accepts only Lean's standard axioms.

```bash
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3.11
```
