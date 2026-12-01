# One-shot prefix cache on the frozen MLX reader

The one-shot cache broadcasts the original single-row prefix and concatenates the actual suffix K/V for each branch. It retains the original positions and causal mask and allocates only the active branch length. MLX still receives dense batched K/V at the attention call. The full batch and original repeated-prefix controls use the unchanged reader. [Frozen reader](../fewrel_native_prefix/) · [Predecessor timing](../fewrel_native_prefix_warm_panel/) · [Protocol](protocol.json)

| Timed prompt scope | Padded full batch | Repeated-prefix cache | One-shot prefix cache |
| --- | ---: | ---: | ---: |
| 12 fresh natural quartets | 340.40 ms, 318.36 MiB | 181.91 ms, 452.53 MiB | **174.86 ms, 268.59 MiB** |
| Generated, no added tokens | 203.71 ms, 238.28 MiB | 124.52 ms, 410.55 MiB | 122.19 ms, 226.00 MiB |
| Generated, +256 shared tokens | 582.19 ms, 519.76 MiB | 221.40 ms, 678.58 MiB | 218.99 ms, 532.94 MiB |
| Generated, +512 shared tokens | 976.04 ms, 574.58 MiB | 340.55 ms, 968.09 MiB | 315.87 ms, 799.41 MiB |

Values are warm elapsed medians and incremental MLX peak medians across matched calls. Natural summaries take the median across quartet medians. The preregistered paired ratios compare the one-shot and repeated-prefix arms by timing block. Median incremental peak fell **40.6%**, and median elapsed time fell **4.8%**. All 12 fresh natural quartets met the registered memory and elapsed thresholds. The one-shot route used less peak memory than the padded full batch on the natural panel and more at the generated +256 and +512 lengths.

The generated admission fixture compared **3,643,392** BF16 cache elements across 18 shape boundaries, including offsets, spare capacity and repeated-update rejection. All matched their registered contracts. The three reader routes also matched all generated A/B bits. After the fixture passed, a separate hash-only sampler selected 12 natural quartets disjoint from the prototype pair and all 12 earlier timing pairs. In warm and timed comparisons each pair of routes matched all **864** natural A/B float32 bit representations. Choice and tie changes were zero. [Generated exactness fixture](fixture.json) · [Clean timing aggregate](../../../results/general_benchmarks_evidence_loss/ld-fewrel-native-prefix-lowcopy.json.gz)

The clean timing process ran after the other model transfer was held and local training finished. The generated admission fixture performed zero measured timing calls. The package pins the original reader and the installed MLX-LM cache, architecture, attention and loader code, plus the MLX runtime and Metal library. Generated fixture values, natural prompts, case identities, logits, labels, and model files stay out of the release. [Run context](run-context.json) · [Source and runtime pins](protocol.json)

~~~sh
python3.11 -B scripts/replay_inputs/fewrel_native_prefix_lowcopy/verify_public.py
python3.11 -B scripts/replay_inputs/fewrel_native_prefix_lowcopy/replay.py \
  fixture --deps /path/to/pinned/deps --model /path/to/pinned/model \
  --output /tmp/fewrel-one-shot-generated.json
~~~

For a timed replay, use the time mode with the same model and framework directories and the separately authorized files supplied through --blind, --input-lock, and --previous-panel. The wrapper runs the generated gate before accessing the natural panel and keeps source inputs in restricted temporary storage. The seal mode uses those three authorized files to verify the natural panel commitment against the archived generated admission without model execution. The public verifier requires only this release and its code dependencies.
