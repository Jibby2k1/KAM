# E439 padded occurrence projection cache

E439 preserves stock B32 inputs exactly. It caches two projected FP32 tensors per padded batch and reruns the original cosine, residual reduction, live scatter and full stable ranking for each request. The original E432 source is carried byte-for-byte under `inherited_e432/`. See `PROSPECTIVE_E439.md` for the physical comparison.

## Generated observation

```text
python3.11 -B fixture_e439.py --device cpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3.11 -B benchmark_e439.py
  --stage-sha256 E439_STAGE_PIN --device cpu --case all --output ABSENT_CPU_AGGREGATE
```

The fixture uses the E432 independent fractional dyadic reference, checks actual original stock and build tensor inputs, and observes cosine and rank execution on every repeated cache call. It detects one-ULP and signed-zero drift even when ranks match. Use `--device cuda` on the same generated fixture and benchmark for an authorized physical RTX qualification. A completed release with failed raw/rank exactness is saved as a safe diagnostic with exit status 2 and unavailable break-even. It cannot qualify the later native work.

## Original fixed native numeric cases

Run generated CUDA qualification on the matching device first. For separately authorized native work, pass one existing mode-0600 E432 eight-array file directly. The original binary and canonical input pins and all selected geometry are enforced. Build neither new case nor feature object.

```text
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python3.11 -B benchmark_e439.py --stage-sha256 E439_STAGE_PIN --device cuda
  --native-role finqa-test --owner-input EXACT_E432_FINQA_NPZ --output FRESH_FINQA_SAFE_JSON
python3.11 -B benchmark_e439.py --stage-sha256 E439_STAGE_PIN --device cuda
  --native-role contractnli-test --owner-input EXACT_E432_CONTRACT_NPZ --output FRESH_CONTRACT_SAFE_JSON
```

The first line above lists the environment variables to export to each invocation. Paths must be canonical absolute paths. The CUDA comparison pins one NVIDIA RTX PRO 6000 Blackwell Server Edition and PyTorch 2.8.0+cu128. Stock and candidate share unchanged TF32-off, highest FP32 and deterministic settings. A CPU invocation supplies portable runtime and logic verification with logical bytes only.

The safe release stores eight fresh, allocator-cleared cold pairs. Each raw cold scope exposes model/panel preload, separate explicit cache build on the cache lane, first complete score/rank, cold total, phase sum and allocator snapshots before, after first and after untimed warming. The common resident warm stream supplies 12 adjacent paired measurements across six ABBA/BAAB brackets. Each warmed result is matched to its cold reference. GPU event measures are whole-stage envelopes. Synchronized elapsed time includes host work. Logical bytes are exact projected tensor payload. Peak allocated and reserved bytes are allocator quantities scoped to the measured process. E439 stores no final scores, cosine, residual products or stable order in the cache. Reference vectors kept for offline parity checks do not supply inference inputs.

FinQA's logical cache is 7,161,920 bytes, including 110,758 padded key occurrences and 1,147 query occurrences. ContractNLI's is 1,751,040 bytes, including 27,232 padded key occurrences and 128 query occurrences. Any positive timing statement requires exact original score bits and stable whole-ranking parity on that same case. The strict reuse estimate separately reports median explicit cache cost and median paired end-to-first overhead. The cold study uses fresh residence inside one initialized process.
