# E663 frozen physical worker

The ready component is `run_e663.py` with a combined-stage manifest. This component includes a generated preflight only. It has no access to owner labels or scoring keys. The independently sealed `source_e663` source module must supply the registered role gate and blinded token-only input. Use the explicit SHA path options in `run_e663.py --help`. The application pins the source and physical manifests before importing a source authority or opening a worker carrier.

The worker compiles its pinned C++17 implementation locally, loads only the correctly purposed exact stock checkpoint, and uses the inherited E568/E632 BF16 forced-MATH causal path. It binds the live compiled library's digest. CUDA, hardware, model, real source and HPG execution have not been exercised here. The local test bodies use generated BF16 bits and an in-memory model stub. The C++ build selection needs the stock Linux compiler on the later worker.

The full stage retains one original unedited two-layout captured host and the raw dose words for each family. The menu plans retain compact binary masks, exact nearest bracket words, canonical membership bitmaps and committed state hashes. Prepared states are private and read-only. The worker recomputes each weighted state from its frozen mask and checks exact SHA before issuing the unchanged full-state hook. The fixed row hook checks all original 68 rows before editing and off-band/issued bits after editing. The on-demand state's compact gather and generation are included in live timing. The first-eight weighted timing state at each layout is tested for exact full-vocabulary repeat.

The packet and role axes follow the prospect ABI. The pre-score `support_metadata_sha256` is SHA-256 of the ASCII prefix `kam-e663-support-metadata-v1` and a newline, followed immediately by canonical C-contiguous `support_indptr`, `denominator_exponent` and `basis_membership` array bytes, in that order. Commissioning binds it without releasing any edited score or weight metadata. Assessment reproduces it on its packed score header. Outer compact metadata spells uint8 as `u1`; NumPy NPY represents that same dtype as `|u1`.

`technical.safe.json` and `score.safe.json` use exact schema constructors in the runner. Technical geometry includes raw, weighted and joint engagement with no sample selection. For a raw scope with no nonzero bands the relative-error maxima are absent because there is no denominator. Weighted maxima use zero for a mathematically zero band and that group still fails the nonzero dose gate. All row/state contents remain private. Technical count or capacity failure leaves no partial score output.

## Generated replay

~~~sh
E663_MAC_SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk sh check_physical_e663.sh /absolute/python3.11 clang++
~~~

This replays exact scalar centroids, raw words, full 68-row weighted hooks, compact packet and call-budget fixtures. The complete 128-family generator audits all stems and physically representable binary support headers, and reproduces the original 3,736 merged states. The local 119.55-second worst-family projection covers compiler-independent CPU plan construction on the generated spectrum. It is not a live GPU or end-to-end inference result. The archived CPU profile streams one family at a time and does not estimate actual role retention memory.
