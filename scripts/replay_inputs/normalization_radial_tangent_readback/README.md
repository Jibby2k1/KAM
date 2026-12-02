# Radial and tangent edits in cloned AdamW states

The formal calculation separates the normalizer's raw gradient into radial and tangent components before pulling it back into a shared encoder. It proves exact local identities for direct raw-coordinate steps. The finite proof also constructs shared-encoder and Adam counterexamples to preservation of that local decomposition under optimization. [40 Lean theorems and exact fixtures](../normalization_radial_tangent_lean/README.md)

The generated L4 experiment clones each of eight source AdamW states per architecture. A matched native update reproduces all eight states exactly, and the common treatment is active on all eight. The same scale is applied across the full, radial-only, tangent-only and scale-only edits at each cloned state. Actual readback uses a separately generated panel of 144 episodes.

| Architecture | Radial component's incremental radial motion MSE | Tangent component's incremental tangent motion MSE |
| --- | ---: | ---: |
| K4 bank | −3.789 × 10⁻⁵ | −1.627 × 10⁻⁴ |
| Widened dot | −3.912 × 10⁻⁵ | −1.885 × 10⁻⁴ |

Each entry is isolated treatment minus scale-only for the squared raw motion in the named direction. The other component induces a smaller change on that axis. Immediate fresh-tape nMSE contrasts remain near 10⁻⁶. These one-step measurements identify different update directions at common states. Late trajectory harm requires a separately randomized full training comparison. HPG job 53820296 completed in the original L4 runtime. [Generated aggregate](generated-v1.safe.json) · [Prospective](PROSPECTIVE_E374.md) · [Full-training finding to explain](../bounded_cross_gradient_training/README.md)
