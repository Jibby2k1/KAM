# E465 packed FP64 retrieval objective benchmark

E465 times one full-batch ordinary mean-positive softmax objective and its analytic gradient in the numerical footprint of a full coefficient matrix. Query/key width is 384 and the two registered synthetic shapes contain 1,024 and 5,600 queries with ragged full inventories. The historical B32 source-order local maximum is the strongest baseline. A uniform padded baseline and the length-bucketed layout use the same original candidates, frozen score field, same matrix multiplication scope and labels. Final per-query losses and weighted-key sums are returned in original row order under every layout. Neither dtype nor the objective changes.

If `s_ij = anchor_ij + 20 q_i W k_j` and `m_ij` is the uniform mass over the positive candidates in list `i`, the row loss is `log Σ_j exp(s_ij) − Σ_j m_ij s_ij`. Its derivative with respect to the full coefficient matrix is the outer product of the query and the weighted sum `Σ_j (softmax_ij−m_ij) k_j`, times the registered scale and equal list weight. This yields the shared whole-matrix product and ridge derivative. The independent loop uses direct per-list calculus. A central directional finite difference checks the derivative, and a complementary antisymmetric calibration fixture creates a known stationary origin and a small finite gradient perturbation. The normalized gradient check uses `max(10⁻⁴, ||reference gradient||₂)` as denominator, alongside a separate absolute bound.

## Run generated validation

Use Python 3.11, NumPy and PyTorch. CPU smoke timings are preliminary and separate from physical HPG results. The numerical receipt excludes clocks. Different numerical runtime versions can still verify the executable's registered tolerance even when exact reduced bytes differ.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c E465_STAGE.sha256
python -B validate_fixture_e465.py > fixture-replay.json
cmp GENERATED_E465.safe.json fixture-replay.json
python -B bench_e465.py --profile smoke --device cpu --threads 1 --output /absolute/path/to/new-local-smoke.json
```

## Physical HPG recipe

Use the owner-authorized runtime and selected Slurm account. The stage itself performs no fetch or submission. The supplied wrapper checks its SHA-256 manifest, uses four CPU threads, and runs both registered shapes. The CUDA invocation must request exactly one permitted Joel RTX through scheduling flags, with the selected device-name substring passed as the sixth positional argument. The CPU invocation requests no GPU and uses the permitted UF DSI account. Place the job result at a fresh owner path. The stage prints only the written aggregate's SHA-256.

```sh
sbatch --account="$CPU_ACCOUNT" --qos="$CPU_QOS" "$STAGE/run_e465.sbatch" \
  "$STAGE" "$PYTHON" cpu "$NEW_CPU_RESULT" "$STAGE_SHA"

sbatch --account="$RTX_ACCOUNT" --qos="$RTX_QOS" --gres="$ONE_AUTHORIZED_RTX" "$STAGE/run_e465.sbatch" \
  "$STAGE" "$PYTHON" cuda "$NEW_RTX_RESULT" "$STAGE_SHA" "$EXACT_GPU_NAME_SUBSTRING"
```

The warm wall clock starts from the already available original CPU matrix and ends after returning the scalar and contiguous full gradient to CPU. They use a contiguous NumPy binary64 layout and can be flattened as a view for SciPy. The GPU bracket includes CPU-to-device / device-to-CPU traffic and synchronizes before and after. The benchmark does not run line search or model training. Source generation, layout planning, CPU packing and one-time upload are listed separately. GPU peaks are measured with all lanes resident. Per-lane packed bytes plus incremental workspace attribute memory to a lane without claiming an isolated device measurement. CPU `ru_maxrss` is process high-water over the run. CPU tensor alias timing has no transfer meaning. Timing orders are six registered complete layout permutations, with raw call timings, relative MAD and paired speed ratios. A small steady-state difference under the speed/variability gates remains measured without a speed declaration.

Registered shape planning gives 53,557 and 290,096 real candidate occurrences. Packed lane buffers combined are roughly 1.38 GB and 7.47 GB, before the raw host corpus, shared query, allocator pools and transient workspace. The larger generation and all CPU packs share the reserved 32 GiB host allocation. CUDA availability is checked against resident size plus workspace headroom. No inference serving or native-task conclusion follows from these generated layouts.
