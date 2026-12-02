#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e230-llama-qkv
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:12:00
set -euo pipefail
umask 077
[[ "$#" == 4 ]] || { printf '%s\n' 'Expected stage, registered model root, fresh output parent, and expected stage manifest SHA.'; exit 2; }
stage=$(cd "$1" && pwd)
model=$(cd "$2" && pwd)
parent=$(cd "$3" && pwd)
pin=$4
[[ "$pin" =~ ^[0-9a-f]{64}$ ]]
cd "$stage"
test "$(sha256sum E230_STAGE.sha256 | cut -d' ' -f1)" = "$pin"
sha256sum -c E230_STAGE.sha256 --quiet
sha256sum -c DESIGN.sha256 --quiet
run="$parent/e230-qkv-${SLURM_JOB_ID:?}"
mkdir -m 700 "$run" "$run/ancestor"
tar -xzf e192-generated-projection-stage.tar.gz -C "$run/ancestor"
(
    cd "$run/ancestor"
    test "$(sha256sum E192_STAGE.sha256 | cut -d' ' -f1)" = bfa941075a3a6941011282d954fe742e45f5a6e3df7a5f402b2577a8b35123e2
    sha256sum -c E192_STAGE.sha256 --quiet
    sha256sum -c INHERITED_E186.sha256 --quiet
)
(
    module load gcc/12.2.0
    module load cuda/12.8.1
    gcc_bin=$(command -v g++)
    nvcc_bin=$(readlink -f "$(command -v nvcc)")
    cuda_root=$(dirname "$(dirname "$nvcc_bin")")
    cuda_lib="$cuda_root/targets/x86_64-linux/lib"
    [[ -e "$cuda_lib/libcublasLt.so" ]] || cuda_lib="$cuda_root/lib64"
    test -e "$cuda_lib/libcublasLt.so"
    test "$("$gcc_bin" -dumpfullversion)" = 12.2.0
    "$nvcc_bin" --version | grep -F 'V12.8.93' >/dev/null
    printf '%s\n' "$cuda_lib" > "$run/cuda-module-lib.txt"
    {
        module list
        "$gcc_bin" --version
        "$nvcc_bin" --version
    } > "$run/build-environment.txt" 2>&1
    "$nvcc_bin" -ccbin "$gcc_bin" -std=c++17 -O3 --shared --cudart shared -arch=sm_120 \
        -Xcompiler=-fPIC,-Wall,-Wextra,-Werror "$stage/projection_bridge.cu" -L"$cuda_lib" \
        -Xlinker -rpath -Xlinker "$cuda_lib" -lcublasLt -ldl -o "$run/projection_bridge.so"
    LD_LIBRARY_PATH="$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        /lib64/ld-linux-x86-64.so.2 --list "$run/projection_bridge.so" > "$run/linked-libraries.txt"
    for library in libcublasLt.so.12 libcudart.so.12; do
        grep -F "$library => $cuda_lib/$library" "$run/linked-libraries.txt" >/dev/null
    done
)
module load pytorch/2.8.0
module list > "$run/stock-pytorch-modules.txt" 2>&1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$run/ancestor:$model:$model/runtime:$model/repo/scripts:$model/repo"
python -B "$stage/fixture_e230.py" --output "$run/replayed-cpu-fixture.json"
cmp "$stage/cpu-fixture.json" "$run/replayed-cpu-fixture.json"
set +e
timeout --kill-after=10s 480s python -B "$stage/run_e230.py" --model-root "$model" --work "$run" \
    --library "$run/projection_bridge.so" --cuda-module-lib "$(cat "$run/cuda-module-lib.txt")" --manifest-sha256 "$pin" \
    > "$run/runner-out.txt" 2> "$run/runner-err.txt"
runner_status=$?
verify_status=2
if [[ "$runner_status" == 0 ]]; then
    python -B "$stage/verify_e230.py" --run "$run" --manifest-sha256 "$pin" --summary "$run/summary.json"
    verify_status=$?
fi
set -e
printf 'runner_exit=%s\nverifier_exit=%s\n' "$runner_status" "$verify_status" > "$run/process-status.txt"
if [[ "$runner_status" != 0 ]]; then exit "$runner_status"; fi
exit "$verify_status"
