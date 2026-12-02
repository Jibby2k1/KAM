# E200 · Staged LAMBADA logit decomposition

E200 is an exploratory replay of E190's 256 passages and 283 gold target steps. The frozen reader uses the same ten conditions, four B8 width buckets, and seven BF16 runtime assignments. It holds one center's four vocabulary projections on-device for each batch, then sends only named scalar summaries to private storage. Both blind diagonal anchors survive until orientation on the grader. The original per-row E190 likelihood and greedy controls must match exactly in all ten conditions and all seven checkpoints before any semantic role map can be read.

The prospective lock uses 0.05 nats per token for the untouched outcome-sufficiency check at each center, with paired 90% conditions on both signed and mean absolute NLL residual. The diagnostic also reports paired 95% conditional loss contrasts, exact top agreement and changes, gold-relative signs, token and word reductions, and gauge-invariant residual size. The practical check concerns average outcome fidelity on this source. Full logit equality and prospective model generalization are outside this study.

Generated numerical checks reproduce the rational E047 directions, both anchor orientations, gauge invariance, first-index leader decisions and exact ties. Integrated CPU replay uses generated tiny BF16 Llama with the original two adapter paths, verifies all ten original arithmetic controls, checks a historical mismatch stops before role access and verifies seed pairing, word versus token weighting and the fixed practical gate. No registered weights, source tokens, semantic roles or historical private scores were read.

## Staging boundary

The GPU archive contains only code, frozen public/count-only receipts and manifests. Use a fresh independent output parent. Give inference the same registered model root and original blind E180 wire used by E190. The original semantic role map and complete private E190 score folder belong only with the separate custody grader. The physical E200 request is one Joel RTX PRO 6000, 30 minutes. GPU numerical canaries and all-in admission are execution-time gates.

The batch wrapper arguments are the source stage directory, registered model root, existing exact blind wire, existing fresh output parent, exact protocol SHA, exact generated numerical fixture SHA and exact lock SHA. From the isolated extracted stage, verify the three manifests before deployment. Preserve separate output and scoring roots for E190 and E200. No submission was made in local staging.

## Post-seal custody

On the authorized grader host, extract the grader source archive. Put neither run's private outputs nor the role map in either source archive. The historical run must contain the frozen E190 score-seal file, terminal, timing admission, and all seven private per-row scalar files. Its immutable seal is in `DECOMPOSITION_LOCK.json`. Supply the fresh E200 score-seal digest as `E200_SEAL_SHA`. The grader can open its role map only after both authenticated runs agree on every original scalar row. A numeric mismatch writes aggregate parity counts, exits 2 and leaves the role map closed.

```bash
python3.11 -B grade_decomposition.py --historical-run "$E190_PRIVATE_COMPLETE" \
  --run "$E200_PRIVATE_COMPLETE" --seal "$E200_SEAL_SHA" --roles "$E180_ROLES_PRIVATE" \
  --output "$NEW_AGGREGATE"
```

The local CPU fixtures require Python 3.11, NumPy, PyTorch, Transformers and the registered adapter module import path. Run the generated numerical fixture and integrated stage fixture with separate fresh `--output` paths. The isolated archive validation includes a byte-exact replay of those fixtures before local staging is declared complete.
