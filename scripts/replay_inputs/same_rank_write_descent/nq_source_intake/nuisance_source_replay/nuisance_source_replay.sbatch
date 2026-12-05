#!/bin/bash
#SBATCH --job-name=kam-nq-nuisance-source
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 2 && "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^[a-f0-9]{64}$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi ]]
[[ -z "${SLURM_JOB_GPUS:-}" && "${SLURM_JOB_ID:?}" =~ ^[0-9]+$ && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
export CUDA_VISIBLE_DEVICES=""

base=/blue/uf-dsi/$USER
owner=$base/kam_nq_nuisance_source_replay_v1
stage=$owner/source
intake=$base/kam_nq_write_learning_intake_cpu_v1
material=$base/kam_nq_write_learning_materialization_cpu_v1
capacity=$base/kam_nq_source_capacity_prefix27_v1
roster=$base/kam_nq_source_roster_prefix27_v1
correction=$base/kam_nq_publisher_train_hf_census_v2
acquisition=$base/kam_nq_publisher_train_hf_v1
archive=$base/kam_nq_upstream_issuer_v1
source_old=$base/kam_nq_source_span_confirm_source_v1
role_old=$base/kam_nq_source_roster_prefix27_results_v1
[[ "$SLURM_SUBMIT_DIR" == "$stage" ]]
for directory in "$owner" "$stage" "$owner/authority" "$owner/results"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c '%a' "$directory")" =~ ^2?700$ ]]
done
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 \
    2bb3bb89ce28aad0fc04d044897ae5c1ca1ea9177f9c088d26a29a98d450dccc PROSPECT.md \
    05c6fefc9d9b5d2e0b5a03dbeb0411322138e59391ca546a36a3f05ea8a66077 "$intake/source/INTAKE.sha256" \
    3cbbbfbce0e67775d472fe99552b0f37236a29e1b836d599cc8772adb7c7fcda "$material/source/ISSUE.sha256" \
    65907f7b6b380656d07d04165e2451107e8a1cf6f9e7bcc036bb4b57f5709b71 "$roster/SOURCE.sha256" \
    fdd7d47bf28cb86cd2b280bf7e83f32e10ee0c1d6e5a8bc32b402db6abeed35e "$capacity/SOURCE.sha256" \
    7fcf3e8c1f89060b4f73defa4a97f6c0c5a915edc67cc078cae8476b68bbb845 "$correction/SOURCE.sha256" \
    eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194 "$acquisition/SOURCE.sha256" \
    09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db "$archive/SOURCE.sha256" \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$intake/source" && sha256sum --strict --quiet -c INTAKE.sha256)
(cd "$material/source" && sha256sum --strict --quiet -c ISSUE.sha256)
for inherited in "$roster" "$capacity" "$correction" "$acquisition" "$archive"; do
    (cd "$inherited" && sha256sum --strict --quiet -c SOURCE.sha256)
done
sacct -X -n -P -j 54250303,54257032,54266860 -o JobIDRaw,State,ExitCode,User,Account,Partition,AllocTRES |
    awk -F '|' -v user="$USER" '
        ($1=="54250303" || $1=="54257032" || $1=="54266860") && $2=="COMPLETED" && $3=="0:0" &&
            $4==user && $5=="uf-dsi" && $6=="hpg-default" && $7 !~ /gpu/ { accepted[$1]++ }
        END { exit (accepted["54250303"]!=1 || accepted["54257032"]!=1 || accepted["54266860"]!=1) }
    '

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$material/source:$intake/source:$roster:$capacity:$correction:$acquisition:$acquisition/hf:$archive:$archive/legacy"
python -BWerror fixture_nuisance_source_replay.py >&2
exec python -BWerror nuisance_source_replay.py --protocol "$stage/PROSPECT.md" \
    --authority "$acquisition/hf/hf-default-train.authority.v2.json" \
    --old-shards "$acquisition/shards" --extension27-shards "$base/kam_nq_source_capacity_prefix27_data_v1" \
    --extension45-shards "$base/kam_nq_write_learning_source_members_v1" \
    --nq-manifests "$acquisition/manifests" \
    --extra-ledger "$base/kam_nq_publisher_train_history_v1/projection-54141634/extra-history.private.json" \
    --old-capacity "$correction/census-54146544/source-capacity.safe.json" \
    --old-seal-dir "$source_old/sealed-54151946" --old-key "$source_old/membership-key.bin" \
    --capacity27 "$base/kam_nq_source_capacity_prefix27_results_v1/prefix27-capacity-54232371.safe.json" \
    --reservation27-dir "$role_old/roster-54250303" --key27 "$role_old/authority/roster-key.bin" \
    --source45-dir "$intake/results/intake-54257032" --key45 "$intake/authority/intake-key.bin" \
    --materialization-safe "$material/results/materialized-54266860/materialization.safe.json" \
    --fresh-key "$owner/authority/fresh-key.bin" --fresh-key-sha256 "$2" \
    --tokenizer-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
    --out "$owner/results/replay-$SLURM_JOB_ID" --seal-roles
