# E218 · Find one vendor projection descriptor that works across layouts

On RTX PRO 6000 with CUDA 12.8.1 and a fixed 32 MiB workspace, cuBLASLt returns **six** distinct configured descriptors across compact and original matrix heights for the registered K4096 by N1024 projection. All six pass both shape checks and actual launches. **Three** descriptors preserve every active BF16 bit across compact M160, expanded M256 with the same row positions, and expanded M256 with moved rows over three seeds and three repeats. They also pass the frozen exact and FP64 sentinel controls. Independently selected shape defaults differ at **597,891/1,474,560** compared sites across three repetitions. Their expanded placement views still agree with one another. [Independent terminal replay](receipts/summary.json) · [Frozen fixture, exactness and timing rules](source/PROTOCOL.md)

Using the first exact descriptor in the registered ordering, the three layouts take **11.67, 16.35 and 16.43 µs** per projection respectively. Compact is faster than expanded prefix in **12/12** paired timing blocks, with median ratio **1.40×**. The separate default pair fails exactness and takes no part in the admitted timing comparison. The successful descriptor binds configured algorithm state. It does not establish that the internal CUDA kernel is identical or that a stock full Llama reader is preserved. The measurements cover generated data and one projection. The registered N6144 follow-up is a separate benchmark. [Raw generated timing and fidelity receipt](receipts/experiment.jsonl)

The first two job attempts stopped before the experiment. The first checked an incorrect patch-build string for the documented module. The second built and verified the fixture, then stopped at the GCC module's linkage-report wrapper. Direct glibc interpreter inspection authenticates both loaded CUDA libraries. The fixture and CUDA source stay identical. Job **53751531** completes in **0:09**. [First build correction](source/CUDA_BUILD_PIN_REPAIR.md) · [Second metadata correction](source/CUDA_LOADER_REPAIR.md) · [Slurm accounting](receipts/slurm-accounting.txt)

```sh
shasum -a 256 -c SHA256SUMS
python3 -B source/verify_receipt.py --receipt receipts/experiment.jsonl --output /tmp/e218-recomputed.json
cmp /tmp/e218-recomputed.json receipts/summary.json
```

## Fused output width N6144

The separate RTX PRO 6000 job **53753018** completes in **0:09**. All **three of three** returned shared descriptors are exact. The independent defaults also pass at this width. The selected shared descriptor gives **61.20 µs** compact, **61.21 µs** wider prefix and **61.23 µs** wider shifted. The width-only paired ratio is **0.999×**. The independently selected compact and wider shifted defaults take **61.21 µs** and **145.00 µs**. Both the shared compact and shared wider path are therefore close to the independent compact default. For this generated case the large advantage over the wider default comes from descriptor selection. The isolated Q/K/V fused geometry still needs a matched projection test on actual checkpoint weights. [Wider aggregate](receipts-n6144/summary.json) · [Generated counts and paired measurements](receipts-n6144/experiment.jsonl) · [Slurm](receipts-n6144/slurm-accounting.txt)
