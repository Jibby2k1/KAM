check_nuisance_materializer() {
    local stage_pin=$1 protocol_pin=$2 manifest_root
    [[ "$stage_pin" =~ ^[a-f0-9]{64}$ && "$protocol_pin" =~ ^[a-f0-9]{64}$ ]]
    base=/blue/uf-dsi/$USER
    owner=$base/kam_nq_nuisance_engineering_materialization_v1
    stage=$owner/source
    nuisance=$base/kam_nq_nuisance_source_replay_v1
    material=$base/kam_nq_write_learning_materialization_cpu_v1
    intake=$base/kam_nq_write_learning_intake_cpu_v1
    roster=$base/kam_nq_source_roster_prefix27_v1
    capacity=$base/kam_nq_source_capacity_prefix27_v1
    correction=$base/kam_nq_publisher_train_hf_census_v2
    acquisition=$base/kam_nq_publisher_train_hf_v1
    archive=$base/kam_nq_upstream_issuer_v1
    for manifest_root in "$owner" "$stage" "$owner/authority" "$owner/results" "$owner/logs"; do
        [[ -d "$manifest_root" && ! -L "$manifest_root" && -O "$manifest_root" && "$(stat -c %a "$manifest_root")" =~ ^2?700$ ]]
    done
    [[ "$(pwd -P)" == "$stage" ]]
    printf '%s  %s\n' "$stage_pin" ISSUE.sha256 "$protocol_pin" PROSPECT.md \
        715e4f1ef73ed4ed6b7ca69f7ff728b467ec61d2f387353d25aa1871c0326d53 "$nuisance/source/SOURCE.sha256" \
        3cbbbfbce0e67775d472fe99552b0f37236a29e1b836d599cc8772adb7c7fcda "$material/source/ISSUE.sha256" \
        05c6fefc9d9b5d2e0b5a03dbeb0411322138e59391ca546a36a3f05ea8a66077 "$intake/source/INTAKE.sha256" \
        65907f7b6b380656d07d04165e2451107e8a1cf6f9e7bcc036bb4b57f5709b71 "$roster/SOURCE.sha256" \
        fdd7d47bf28cb86cd2b280bf7e83f32e10ee0c1d6e5a8bc32b402db6abeed35e "$capacity/SOURCE.sha256" \
        7fcf3e8c1f89060b4f73defa4a97f6c0c5a915edc67cc078cae8476b68bbb845 "$correction/SOURCE.sha256" \
        eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194 "$acquisition/SOURCE.sha256" \
        09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db "$archive/SOURCE.sha256" \
        | sha256sum --strict --quiet -c
    sha256sum --strict --quiet -c ISSUE.sha256
    (cd "$material/source" && sha256sum --strict --quiet -c ISSUE.sha256)
    (cd "$intake/source" && sha256sum --strict --quiet -c INTAKE.sha256)
    for manifest_root in "$nuisance/source" "$roster" "$capacity" "$correction" "$acquisition" "$archive"; do
        (cd "$manifest_root" && sha256sum --strict --quiet -c SOURCE.sha256)
    done
    module load pytorch/2.8.0
    source "$base/venvs/kam/bin/activate"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
    export CUDA_VISIBLE_DEVICES=""
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export PYTHONPATH="$stage:$nuisance/source:$material/source:$intake/source:$roster:$capacity:$correction:$acquisition:$acquisition/hf:$archive:$archive/legacy"
}
