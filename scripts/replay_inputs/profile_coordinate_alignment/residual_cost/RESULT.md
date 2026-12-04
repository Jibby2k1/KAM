# The late rotation has a helpful component and overshoots

All **24** same-arm late rotations and all **24** opposite-arm transfers point partly toward the held residual, while the full move makes squared error worse. The classification holds at all three registered rank cutoffs. The archived rotations therefore contain a signed component that transfers across query maps and overshoots at full size on the tested held folds. [Preregistered decomposition](PROSPECT.md) · [Original held result](../RESULT.md) · [Exact aggregate](held-alignment-residuals.safe.json)

For identity residual \(r\) and fitted correction \(d\), the gain from a fraction \(\alpha\) of the move is \(2\alpha\langle r,d\rangle-\alpha^2\lVert d\rVert^2\). On these represented predictions the squared error is below baseline between zero and the break-even fraction \(2\langle r,d\rangle/\lVert d\rVert^2\). That fraction ranges from **0.399 to 0.868** across the 48 nominal recipient-and-map comparisons.

| Source | Same-arm break-even fraction, mean [min, max] | Opposite-arm break-even fraction, mean [min, max] | Same-arm family views that improve under the full move |
| --- | ---: | ---: | ---: |
| HotpotQA | 0.676 [0.522, 0.839] | 0.613 [0.446, 0.868] | 268/828 |
| 2Wiki, unlinked | 0.563 [0.441, 0.719] | 0.524 [0.399, 0.769] | 258/888 |

[Figure](../../../../docs/demo/media/held-alignment-overshoot.png) · [Vector PDF](../../../../docs/demo/media/held-alignment-overshoot.pdf) · [Plot source](plot_residual_overshoot.py)

The table averages fixed cells. Each family contributes one view per fixed fit and query map. Individual responses vary even when every pooled cell overshoots. The identified fraction uses the later residual from the same archived family, and estimates become available only after that residual is observed. A calibrated prediction would require its own frozen design on fresh families. The straight chord can reduce error by contracting distances. A checked two-dimensional example has no improvement available anywhere in the orthogonal class. [Shape-preserving comparison](../formal/orthogonal_damping/VERIFICATION.md) [Lean proof of the gain and its scale law](../formal/held_gain/VERIFICATION.md)

HiPerGator CPU job **54161578** completed in **10 seconds**. It reproduced the published 72-cell alignment receipt byte for byte. Each new comparison verifies the gain and cross-trace identity using exact rationals of the represented coordinates. The worst arithmetic enclosure for the original squared-error change is below **4.5 × 10⁻¹²** and all 48 nominal signs are certified. The released aggregate SHA-256 is `6d09ad940ad5708e14fa78ae38501a3d81e15a3640d600b6ce9367181f216ff8`. [Arithmetic, fixtures and source custody](EXECUTION.md)
