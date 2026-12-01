# Generated prefix-overlap admission

The frozen sweep varied batch size, prompt length and shared-prefix length. An independent generalized one-shot cache retained the original broadcast and active suffix append. The immutable earlier implementation stayed in place. All **1,089,536 BF16 cache elements** matched stock repeated-prefix K/V on the six generated cache configurations, with exact offsets and active capacities. At batch four they also matched the frozen one-shot cache. [Earlier one-shot study](../fewrel_native_prefix_lowcopy/) · [Generated protocol](protocol.json)

| Batch | Prompt tokens | Shared tokens | Matching A/B output bits by element | Choice or tie changes |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 128 | 32 | 2 / 4 | 0 |
| 2 | 128 | 96 | 2 / 4 | 0 |
| 4 | 128 | 64 | 3 / 8 | 0 |
| 4 | 512 | 128 | 8 / 8 | 0 |
| 4 | 512 | 384 | 8 / 8 | 0 |
| 4 | 1,024 | 768 | 3 / 8 | 0 |
| 8 | 512 | 256 | 7 / 16 | 0 |
| 8 | 512 | 384 | 7 / 16 | 0 |

The output comparison uses padded full-batch inference and generalized one-shot prefix inference. **40 of 72** A/B float32 elements matched bit for bit. The preregistered gate required exact bits at all eight cells, so the process stopped before any timed measurements. The zero observed choice or tie changes describe this generated check. The cache equivalence test by itself leaves the cause of the downstream readout differences unresolved. [Generated-only admission receipt](../../../results/general_benchmarks_evidence_loss/ld-fewrel-native-prefix-crossover-admission.json)

~~~sh
python3.11 -B scripts/replay_inputs/fewrel_native_prefix_crossover/verify_public.py
python3.11 -B scripts/replay_inputs/fewrel_native_prefix_crossover/replay.py --check-design-only
~~~

The design check is CPU-only. To reproduce the generated device admission with an authorized local copy of the pinned runtime and model, run the replay script with --deps, --model and a fresh --output. The source closure verifies actual backend and model artifact fingerprints. It neither accesses natural data nor includes weights.
