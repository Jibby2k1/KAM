# Post-SiLU rotary position on unseen copy delays

Fit bank-free T4 models with 63,248 parameters per arm and the same initial tensors, examples, order and optimizer. Both arms apply \(2\operatorname{SiLU}\) to projected Q and K and use the same masked SDPA. The additive arm adds sinusoidal positions to the input. The rotary arm removes the input sinusoid and rotates Q/K after SiLU. [Design](DESIGN.md) · [Frozen protocol](protocol.json)

The generated delayed-copy task uses a high and a low token to encode a relative delay. Training covers all component token identities and 24 complete delay codes. Eight entire combinations remain held out. Both arms train at width 48 and offset zero. The test pairs each width-48 tail with its original width-80 episode and scores the wide sequence at offset zero, +193, or −241. [Prospective data and fidelity](receipts/manifest.json)

| Test cell | Additive | Rotary | Rotary minus additive |
| --- | ---: | ---: | ---: |
| Unseen delays, width 80 at unseen offsets | 14.29% | 12.60% | −1.69 pp [−3.73, +0.34] |
| Known delays, width 48 at native positions | 57.49% | 46.53% | −10.97 pp [−21.35, −2.00] |
| Known delays, width 80 at native positions | 13.57% | 38.98% | +25.41 pp [15.89, 38.98] |
| Known delays, width 80 at offset +193 | 12.85% | 38.98% | +26.13 pp [17.16, 37.26] |
| Known delays, width 80 at offset −241 | 13.51% | 38.98% | +25.46 pp [16.38, 38.02] |

The unseen-delay primary gate and short-known noninferiority guardrail both missed. The consistent known-delay result at width 80 is a separate descriptive transfer result. Changing the positional design addresses absolute shift sensitivity on these inputs. Learning new delay-code combinations remains an independent challenge. The paired intervals retain the three seed effects and resample seeds and shared episodes. [Aggregate and per-seed outcomes](receipts/aggregate.json)

The post-SiLU rotary score matched the independent relative-angle formula to \(1.71\times10^{-14}\) in FP64 and \(2.61\times10^{-6}\) in FP32. The trained rotary models preserved every answer across the two signed offsets on both test panels. The maximum absolute FP32 logit difference across 913,920 comparisons was \(4.32\times10^{-5}\). All six fits and thirty checkpoints sealed before test, and an independent freeze reproduced the eight data archives byte for byte. [Verification](receipts/independent-verification.json)

Median fit process CPU was 14.34 s additive and 20.85 s rotary. The three-worker wave took 43.42 s under the recorded host load. The clocks are descriptive and rotary changes the operation count. [Fit and timing receipts](receipts/wave-finish.json)

## Replay

The verifier checks aggregate arithmetic, fit lineages, and numerical gates. Its optional data check regenerates the exact arrays in memory with NumPy 2.4.6. Model, optimizer and per-episode tensors stay in scratch. Use the [parent source replay](../contextual_qk_geometry/README.md) to stage the pinned upstream code into a fresh local path before fitting.

```sh
package=scripts/replay_inputs/contextual_qk_rotary_copy_transfer
python3.11 -B "$package/verify_public.py" --data
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3.11 -B "$package/rotary_copy.py" freeze --geometry "$GEOMETRY" --work "$WORK"
python3.11 -B "$package/run_wave.py" --geometry "$GEOMETRY" --work "$WORK" --workers 3 --schedule "$WAVE"
python3.11 -B "$package/rotary_copy.py" infer --geometry "$GEOMETRY" --work "$WORK"
```

Full replay uses Python 3.11, Torch 2.10.0 and NumPy 2.4.6 on the registered CPU configuration. Choose fresh paths outside the repository for all generated arrays and receipts.
