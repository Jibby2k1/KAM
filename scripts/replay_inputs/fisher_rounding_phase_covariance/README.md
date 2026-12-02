# Test a phase model for the terminal cast

Replay all six E278 terminal diagnostics exactly before making a release decision. Analyze actual FP32 pre-cast and BF16 post-cast logits at the same native inputs and under the same frozen class probabilities. Restrict the predicted rounding component to coordinates at least one bin inside one signed normal exponent band, and retain uncast values elsewhere. The shaping comparison retains **96.8–97.4%** of coordinates and **97.6–98.5%** of probability mass at the two radii.

| Shaping direction, 0.025 rad | Observed restricted cast | Uniform independent phases | Uniform shared row phase |
| --- | ---: | ---: | ---: |
| WikiText even midpoint | 0.080621 | 0.079062 | 0.079186 |
| TinyStories even midpoint | 0.081984 | 0.086296 | 0.086139 |
| WikiText central secant | 0.038770 | 0.045978 | 0.045639 |
| TinyStories central secant | 0.041657 | 0.042218 | 0.042628 |

For the even midpoint increment above the uncast lane, both phase models pass the **25%** error threshold at both radii for **all six** shaping seeds. For the central increment, both pass in two TinyStories seeds and zero WikiText seeds. The central transfer gate therefore stops. The agreement on the midpoint cannot distinguish the two phase-coupling models on these panels.

The two models share the same phase for a coordinate's baseline and signed endpoints. Their treatment of phase coupling across classes differs. The measure describes the terminal BF16 cast on six frozen development fits and keeps exponent boundaries, upstream changes and the recast residual outside its expected increment. [Exact scalar phase result](../uniform_quantized_secant_lean/README.md)

**HPG.** UF DSI L4 job `53779482` completes in **19 seconds** after the generated phase fixture and native B16 readiness. [Aggregate](aggregate.json) · [Generated admission](generated-admission.json) · [Independent decision verification](independent-verification.json) · [Frozen protocol](PROTOCOL_E285.md) · [Independent staging review](AUDIT.md) · [Source stage](e285-verified-phase-covariance-stage.tar.gz)
