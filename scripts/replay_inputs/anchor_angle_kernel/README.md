# Evaluate an exact angular rank decision without per-row inverse trigonometry

Compare the two compiled float64 operations after the dot products, norms and uncertainty radii are ready. For normalized radii $r,s$, the sine of the angle sum is $r\sqrt{1-s^2}+s\sqrt{1-r^2}$. Its cosine is $\sqrt{1-r^2}\sqrt{1-s^2}-rs$. A constant sine/cosine addition gives the same fixed clearance used by the arcsine test. Reuse the arcsine reference near boundary values or a normalized cosine close to one. [Frozen setup](protocol.json) · [Numerical reference](../anchor_uncertainty_angles/README.md)

The first and independent replay validate **371,040** pairs, with **two individual factor decisions** per pair. Every bit matches. All **4,800** deliberately near-boundary factor tests use the same reference fallback. No ordinary generated factor falls back. Across widths 16 and 64 and batches 4,096 and 16,384, median paired operation time is **0.280–0.288×** the inverse-trigonometric reference. This is a savings of about **71–72%** for the operator. The original shared dot-and-norm preparation is measured separately, with no other model or input cost included. [Full operator setup and timings](../../../results/general_benchmarks_evidence_loss/ld-generated-anchor-angle-kernel.json) · [Independent second timing](independent-replay.json)

On the original local ARM64 host, Clang 21 required explicitly selecting the installed macOS 26.5 SDK. The default macOS 27 SDK's link stubs used architectures not supported by the available linker. The command below uses the working SDK path. This build uses no accelerated approximate math and contracts no multiply-add. Compiler and platform changes require checking the recorded boundary decisions again.

~~~sh
clang++ -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk \
  -std=c++17 -O3 -ffp-contract=off -fno-fast-math -dynamiclib \
  scripts/replay_inputs/anchor_angle_kernel/angle.cc -o "$KERNEL"
OPENBLAS_NUM_THREADS=1 python3.11 -B scripts/replay_inputs/anchor_angle_kernel/run.py \
  "$OUTPUT" "$KERNEL" scripts/replay_inputs/anchor_uncertainty_angles/run.py
~~~
