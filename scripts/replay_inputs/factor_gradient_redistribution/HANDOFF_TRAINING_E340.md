# E340 · Matched training and generated development

All frozen E340 source bytes are preserved. The training coordinator additionally authenticates the exact passing generated L4 receipt from job 53805928, the full pinned E337/E320 source closure, the safe E337 ancestor and the new E340 generated support commitments. Use the same assembled ancestor directory that passed the physical canary. An E337 source-only archive with only the E320 replay subset needs the rest of the original checksum-identical E320 source closure in its parent directory. No ancestor model weights are needed.

## Operate in three owner-local phases

Use fresh absolute, owner-controlled paths. Set PIN to the exact digest of E340_TRAINING_STAGE.sha256. E337_SAFE is the exact decompressed ancestor aggregate with digest `695975ceb27183870ee2a8052562b1ddfcb4743dc2ba957bf36b68889a300222`. CANARY is the exact verified E340 L4 JSON with digest `7bac4e01be46203c18af3c15ab47b85464417f2fedad9c63703f734a825d2b6c`.

~~~sh
sbatch "$STAGE/e340_owner_cpu.sbatch" "$STAGE" "$PIN" "$PARENT" "$E337_SAFE" "$CANARY" prepare \
  --output "$PREPARED"
~~~

Prepare replays the exact certified canary tape, generates and binds all five fresh matched fit tapes plus the independent causal-development tape, and authenticates measured role disjointness. It records paired seed-by-architecture initial tensor hashes and the fixed ordered assessment null denominators. Preparation uses the same Torch 2.8 CUDA build even though the work runs on CPU. Local Torch 2.10 reproduced carrier and teacher hashes but differed on the stochastic response hash. If a native CPU node fails that exact check, first inspect CPU architecture and retry the same unchanged CPU computation on the successful hpg-turin node class within the allowed reservation ceiling. The exact response requirement continues to apply.

After the preparation receipt passes, use its exact digest. All 30 fit slots use one non-Bala UF DSI L4 each, the pinned physical stack, a 10-minute Slurm limit, 480-second application cutoff and 4 GiB CUDA allocator cap. Array concurrency is two. Create a fresh mode-0700 CELLS directory before dispatch.

~~~sh
sbatch "$STAGE/e340_fit.sbatch" "$STAGE" "$PIN" "$PARENT" "$E337_SAFE" "$CANARY" \
  --prepare "$PREPARED" --prepare-pin "$PREPARED_PIN" --cells "$CELLS"
~~~

Each slot uses exactly 1,536 optimizer updates on its signed seed's ordered B12 × 24 tape. Models of a matched seed and architecture start from the same parameter digest and empty fused AdamW state. Ages 0, 256, 768 and 1,536 have separate native causal development metrics and new checkpoint receipts. All stored model files are newly produced E340 tensors, mode 0600. The worker reads each back immediately to verify bits. Epoch clocks include the matched gradient observation overhead. Composite gradient and realized AdamW step norms are measured on real update indices 0, 255, 767 and 1,535. An exact causal-development loss uses the inherited E320/E290 scale and prefix-only label exposure. The late vector is normalized using that one common reference value.

Terminal probes reuse the exact E337 feature observation and affine ridge on 96 calibration and 192 assessment groups. The fit reports normalized width-four block accuracy and loss plus raw width-four, pre-head width-32, oracle, crossed and unmodulated controls. The scored role stores only the 192 ordered two-block squared-error sums and null sums plus 384 ordered late nMSE values. These private arrays stay on HPG. Probe and causal observations are outside the recorded update segments.

~~~sh
sbatch "$STAGE/e340_owner_cpu.sbatch" "$STAGE" "$PIN" "$PARENT" "$E337_SAFE" "$CANARY" reduce \
  --prepare "$PREPARED" --prepare-pin "$PREPARED_PIN" --cells "$CELLS" --output "$RESULT"
~~~

The reducer authenticates all 30 complete indexed terminal receipts before opening the private score rows. It independently reproduces the terminal probe block R² and late nMSE points, then runs exactly the inherited fixed-seed MT19937 paired 4,096-draw reducer with the worst block recomputed within every draw. The safe result includes per-fit aggregate clocks, rows, and gradient-geometry summaries. The architecture decisions remain separate. Previous held locks and model weights stay closed regardless of the result. Select only the safe aggregate and explicitly approved safe receipts for readback.

## Verified local scope

The inherited rational checks and the new generated CPU runner fixture are separate. The local Torch 2.10 fixture applies two real B12 × 24 steps per arm on both architectures, checks new checkpoint roundtrip, runs the full 384-episode and 192-group readouts with oracle and balanced negative controls, and verifies both outcomes of the matched 30-cell decision. The independent local source check counts full generated tape custody using a local-only canary receipt in memory. The physical admission keeps its exact real receipt and remains a separate prior qualification. No old training checkpoint, parent held tape, or HPG access was used to prepare this runner.
