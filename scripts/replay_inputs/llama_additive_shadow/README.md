# E517 · Complete-state additive-shadow replay in Llama

The fixture replays the full residual tensor immediately after stock attention and residual addition, before the stock MLP. It uses a real, newly initialized three-layer Transformers 5.14 Llama in BF16 with grouped-query attention and SDPA. It edits one registered generated layer, zero-based layer 1. The two ragged shapes are B3×24 and B4×32. Each shape has two same-position reciprocal donor directions and four cells: host, K-only, V-only and joint K+V. Each edit uses the same original six source positions and the same projected donor operands across its corresponding cells.

## Exact continuation and dose

All 16 cells have bitwise-identical captured and uninstrumented terminal logits, and exact complete residual replacement reproduces the stock block output and all terminal logits. Every continuation receives the same mask, absolute positions and RoPE state. Within each factorial the incoming residual, normalized query state and pre-edit Q/K/V projections match bitwise. The authentic edits match the donor on the six positions and preserve all off-edit bits. The four norm-only negative controls fail parity because the saved residual remains unedited. Repeated baseline and nearest-shadow outputs are bitwise identical. Generated parameter bytes remain unchanged.

The shadow is computed from exact BF16 integer coefficients at unit \(2^{-133}\), then rounded to BF16 nearest-even. It moves 397–797 of 3,456–6,144 activation coordinates per geometry/direction, with Frobenius rounding displacement 0.00156–0.00247. The realized local mixed residual norm is 0.01255–0.01766. The size of either norm alone gives no output sign guarantee.

Across 14 generated rows, varying the anchor between coordinatewise floor, nearest and ceiling changes the sign or tie status of the NLL transport in one row and the NLL rectangle in two. For the signed logit margin the corresponding counts are eight and five. These are sensitivity observations for a random model. Floor and ceiling are directed input bounds. Their output values supply no general output bracket.

The independent bit test checks all 65,280 finite BF16 words and 4,096 exact random arithmetic cases, including one out-of-range rejection. A constructed case demonstrates why going through binary64 is insufficient even to round a sum of three BF16 operands correctly. The exact value \(1+2^{-8}+2^{-133}\) lies above a BF16 midpoint and rounds up. Binary64 loses the smallest increment, then nearest-even BF16 rounds down.

## Scope of the measured decomposition

The [E516 identity](../kv_readout_composition_lean/README.md) holds exactly on the rational lift of every returned score. The shadow anchor is the reported finite BF16 state. Each term for an ideal real anchor would be within \(L\) times the exact shadow displacement norm of the term at the rounded anchor *if* the same ideal suffix has the stated finite Lipschitz bound between those two states. Comparing physical BF16 to such an ideal suffix additionally requires a numerical forward-error bound. The fixture measures neither premise. An end-to-end interaction can remain exact when its two components change under the finite anchor.

## Replay and possible scale-up

The sealed fixture ran with Apple CPU, one Torch thread, PyTorch 2.10.0 and Transformers 5.14.0 with the exact source hash in the fixture. The detached run checks both the bundled E500 patch bytes and the prospect before constructing a newly initialized model. It consumes no native rows, checkpoints or outcomes.

~~~sh
shasum -a 256 -c E517_STAGE.sha256
PYTHONPATH="$PINNED_TRANSFORMERS_INSTALL" python3.11 -B fixture_e517.py | cmp - GENERATED.safe.json
~~~

The local test uses 76 short forwards. It deliberately reconstructs the MLP after a full stock selected-block forward and makes no efficiency claim. For a possible native B8×192×4,096 continuation, each complete BF16 cut tensor would occupy 12 MiB. Four factual cut tensors and three rounded shadows total 84 MiB before workspaces and donor buffers. The current integer implementation intentionally caps at 64,000 scalar coordinates, so the native case would need an independently checked vectorized or blockwise exact quantizer. The full native vocabulary and possible mixed precision would also need a separate numerical admission. Use a physically generated same-mask probe and original target-position head gathering before proposing a budget for a single GPU. Any later study needs separate single-layer calibration, positive control and fresh assessment. The E500 multi-layer selection is insufficient for this purpose.
