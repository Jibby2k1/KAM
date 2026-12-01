# Compute only the answer logits after a full batch of four views

Keep the same 36 FewRel quartets, full uncached Llama decoder, padded input, prompt preparation and BF16 precision as the NVIDIA shared-prefix comparison. Gather each last real hidden state, then either compute the whole vocabulary or multiply by the two frozen A/B rows. The restricted readout retains 16 KiB of contiguous weights. [Frozen protocol](protocol.json) · [Full-result predecessor](../fewrel_llama_shared_prefix_hpg/README.md)

In 108 interleaved timed pairs, the paired median elapsed ratio is **0.98211 [0.98057, 0.98275]**. Absolute medians are **43.27 versus 42.64 ms** and p95 falls **45.51 to 44.80 ms**. Peak allocation is unchanged before accounting for the small persistent weight slice; the adjusted paired median ratio is **1.00025**. The timed improvement misses the registered 2% floor.

All **589,824/589,824** checked warmup hidden-state bits agree. The restricted readout matches **783/864** timed A/B logit bits and all 108 pooled and 432 individual decisions or ties. Maximum raw logit difference is **0.125** and maximum margin difference **0.250**. The generated, warmup and timed raw-bit requirements all fail. A changed projection shape can change finite-precision results even when it reads the same math rows and states. Joel Harley job **53707804** completed in **1:09** on one RTX PRO 6000. [Count-only results](receipts/aggregate.json) · [Fidelity](receipts/fidelity.json) · [Scheduler](receipts/scheduler.txt)

~~~sh
tool=scripts/replay_inputs/fewrel_llama_restricted_head_hpg
python3.11 -B "$tool/verify_result.py" --work "$tool/receipts"
~~~

Source replay uses authorized read-only access to the same selected FewRel panel and registered model. The archived batch file shows the arguments. Raw natural scores and source labels are absent from these receipts.
