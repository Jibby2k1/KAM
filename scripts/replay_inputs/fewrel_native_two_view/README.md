# Two-view retention for frozen SmolLM3

The prior FewRel study used four orientation-aligned A/B views of each sentence. A retrospective two-view subset gave 30/48 paired exact matches versus 31/48 with four. Its paired interval missed the five-point retention floor. This fresh comparison creates real BF16 batches of two and four, with explicit role phrasing and the same frozen SmolLM3-3B. It also separates agreement with the four-view reference from gold-answer correctness. [Prior outcome](../fewrel_smollm3_role_replication/README.md)

## Frozen comparisons

Select 32 calibration and 96 test pairs per primary family from the pinned FewRel training source, excluding 160 previously selected native pairs. The stages contain 96 and 288 pairs. Each pair contains two independently worded source sentences with opposite annotated endpoint order. Reserve a separate clean timing panel of 12 pairs per family before opening the new test. A score is aligned so a positive value favors the earlier physical mention as the relation's source endpoint. All model calls use the same model, chat template and exact literal one-token continuation choices.

- **Four-view reference.** Batch both roles and both option layouts together.
- **Fixed two.** Ask both roles while placing the earlier mention second in both option lists.
- **Staged full.** Run the initial two and the complementary two in separate batches. Its average can differ numerically from one batch of four.
- **Adaptive.** Calibrate a threshold per family as the largest observed initial-to-reference error over both sources in each calibration pair. Early acceptance requires a strictly larger absolute initial margin. If that check defers, run the complementary two and average both stage means.

The gold target is absent from the inference rows. Calibration uses reference logits without gold. Grading uses source labels only after locking the test scores. The maximum of 32 calibration pair errors yields a marginal exceedance bound of 1/33 under exchangeability within the fixed family. A separate Lean result identifies why the initial guard also needs a safe fallback. [Protocol](protocol.json) · [Lean conditions](../adaptive_two_view_certificate/README.md)

Quality requires a paired 95% lower bound within five percentage points of the four-view reference. The adaptive arm must also match at least 99% of reference source decisions and save at least 20% of views. The primary interval is conditional on the three fixed families. Descriptive model-forward durations for the diagnostic comparison are distinct from direct end-to-end timings of an eligible policy. [Separate timing protocol](timing-protocol.json)

## Replay

Use Python 3.11 with NumPy, MLX 0.32.5 and MLX LM 0.32.2 on Apple Metal. Reconstruct the [pinned FewRel split](../fewrel_role_source/README.md) and [verified SmolLM3 assets](../fewrel_smollm3_role_replication/README.md). Keep the authorized source, runtime, model and all private outputs outside the repository. The CPU selection replay reproduces both selection seals, including both prior prompt manifests. The earlier prompt manifests share the same exact reader input bytes.

~~~sh
python3 replay.py select --source "$SOURCE" --work "$COMPARISON" --timing "$TIMING"
python3 replay.py score-calibration --work "$COMPARISON" --model "$MODEL"
python3 replay.py calibrate --work "$COMPARISON"
python3 replay.py score-test --work "$COMPARISON" --model "$MODEL"
python3 replay.py summary --work "$COMPARISON" --source "$SOURCE"
python3 replay.py time --work "$COMPARISON" --timing "$TIMING" --model "$MODEL"
~~~

The runtime loads from the replay environment's Python paths. Output directories are fresh at selection. Scoring can resume existing private files after checking their input and runtime commitments. Comparison and timing wall-clock values vary by execution. The original archive contains only aggregate data and input or score commitments.

## Fresh outcome

Four views recover **163/288** gold pairs. Fixed two recovers **147/288** and misses the paired lower-bound rule, with a gap of **−5.56 points [−11.81, +0.69]**. Adaptive recovery is **163/288**, matching all **576** reference source decisions. It early accepts **71** sources and saves **6.16%** of views, below the registered 20%. Staged full and the one-batch reference also agree bitwise on all **4,608** scored A/B logits. No policy qualifies for the sealed end-to-end timing panel. [Comparison aggregate](receipts/comparison-aggregate.json) · [Timing eligibility receipt](receipts/timing-aggregate.json)

~~~sh
python3 verify_public.py
~~~
