# Isolated NOAA factorial score and grade driver

The evaluation lock pins the original materialization and code. Run the generated fixture locally with Python 3.11 and NumPy. This requires renderer source and the pinned E142 visible oracle.

```sh
python -B evaluate.py fixture --materializer ../materialize.py --oracle "$ORACLE"
```

On an authorized RTX PRO 6000 allocation, create a new directory for private scores. Use the same offline PyTorch 2.8.0/CUDA and registered Llama loader dependencies as the E143 job, including its existing helper, CUDA loader and model bundle. The evaluator checks exact helper and loader hashes plus the complete registered Llama runtime receipt. Its score function invokes the unchanged E143 CUDA reader and full-vocabulary last-row projection under BF16 autocast. For a passing B4 canary, each original prompt batch and right-padding treatment match E143. Earlier per-view logits were never accessed, so cross-run raw bit parity is unmeasured.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$MODEL:$MODEL/runtime:$MODEL/repo/scripts:$MODEL/repo"
sh run.sh "$NEW_PRIVATE_WORK" "$PRIVATE_PANEL" "$E142_TRUTH" "$ORACLE" \
  "$E143_HELPER" "$E143_CUDA_LOADER" "$MODEL"
```

Stage `evaluate.py`, `evaluation-lock.json`, `run.sh`, the three pinned `nhc_*.py` files, the pinned E142 `oracle.py`, and the factorial `admission.json`. The score producer additionally requires the four blind JSON inputs for its requested phase. The grader receives just the generated, development or test truth file whose score seal exists, with its own SHA-256 check. Original natural truth comes from the separate E142 panel. The full/raw references for held evaluation use the same two target records retained in all arms. The source-scope and before/after checks are already in the materialization receipt.

The driver first seals both synthetic batch arrangements. It stops on synthetic competence failure. A numerical parity failure can use the single-prompt fallback only if synthetic competence holds. The driver then seals four genuine development arms and tests the prespecified target/ISO gate. A failed gate exits cleanly before accessing test inputs, labels or outcomes. Passing the gate gives all four unchanged arms access to the held phase. A scored phase can be resumed for grading via `evaluate.py grade` after its existing score seal. A mechanical score retry after a partially written phase uses fresh score outputs and identical pinned configuration. Keep previously sealed stages and their receipts. No model scores were produced during CPU fixture work.

The previous untouched Llama B4 run spent 22.08 seconds on one 864-view arm at 495–528 tokens. Expect roughly 90–110 seconds for four B4 held arms, plus device loading, generated B1/B4 scoring and development. The three isolated invocations load the same checkpoint independently. A 25-minute pilot ceiling has room for those loads and the slower B1 fallback, subject to scheduler behavior. No throughput claim follows from this setup.

Only `decision-*.json`, `score-seal-*.json`, and the lock are eligible for aggregate handoff. Keep scores, prompts and all truth files with the private run. The test decision contains fixed-block paired bootstrap contrasts and deterministic baseline counts in addition to the four aggregate arms. The earliest, latest, first/last displayed and typed references share the same target timeline across all arms. No row IDs are written to those output receipts.
