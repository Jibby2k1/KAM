# Recombining the two fitted models

Use the refit first-byte distribution and the ordinary model’s conditional distribution of tokens given that byte. All entries are average calibrated loss savings after 512 updates. The reverse column uses ordinary first bytes and refit conditionals relative to ordinary. The two composites require two forward passes. They give a diagnostic of where information changed, not a single-model accuracy result.

| Slice | Source | vs ordinary | vs refit | vs fixed | vs exposure | Reverse |
|---|---|---:|---:|---:|---:|---:|
| Native | FineWeb | -3.029 | -0.264 | +1.328 | +1.267 | +0.264 |
| Native | C4 | -2.594 | -0.436 | +1.090 | +1.552 | +0.436 |
| Native | arXiv | +43.363 | +9.461 | +4.500 | -4.470 | -9.461 |
| Native | PubMed | +41.999 | +7.247 | +1.925 | -2.301 | -7.247 |
| Matched | FineWeb | -1.075 | -1.946 | +7.836 | +6.433 | +1.946 |
| Matched | C4 | -1.152 | -2.023 | +7.820 | +6.422 | +2.023 |
| Matched | arXiv | +3.822 | -5.192 | +13.447 | +11.966 | +5.192 |
| Matched | PubMed | +3.374 | -4.646 | +12.819 | +11.339 | +4.646 |
| Letters | FineWeb | -4.431 | -0.499 | -3.884 | -2.036 | +0.499 |
| Letters | C4 | -4.554 | -0.762 | -4.065 | -2.182 | +0.762 |
| Letters | arXiv | -3.281 | -3.945 | -4.289 | -10.454 | +3.945 |
| Letters | PubMed | -5.572 | -1.328 | -6.835 | -5.512 | +1.328 |
| Formatting | FineWeb | +41.881 | +1.042 | -6.430 | -13.946 | -1.042 |
| Formatting | C4 | +61.465 | +2.473 | -10.367 | -22.603 | -2.473 |
| Formatting | arXiv | +359.465 | +28.605 | -28.776 | -101.479 | -28.605 |
| Formatting | PubMed | +528.639 | +39.706 | -23.361 | -122.397 | -39.706 |
| Compact | FineWeb | -2.282 | -0.218 | +1.087 | +1.083 | +0.218 |
| Compact | C4 | -2.004 | -0.319 | +0.938 | +1.343 | +0.319 |
| Compact | arXiv | +21.274 | +7.350 | +3.605 | -0.912 | -7.350 |
| Compact | PubMed | +17.155 | +4.769 | +1.770 | +1.361 | -4.769 |

Millinats per token for all slices except compact, measured in millibits per suffix byte. The compact series uses a different set of positions. Positive values favor the composite. These panels were opened previously.
