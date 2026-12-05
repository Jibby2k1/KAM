#!/usr/bin/env bash
set -euo pipefail

study="$(cd "$(dirname "$0")" && pwd)"
repository="$(git -C "$study" rev-parse --show-toplevel)"
build_commit=29db1fa2a4c0f63fe4401744718cd166d1cc77b1
stage_root="${1:?pass a new output directory}"
mkdir "$stage_root"
stage_root="$(cd "$stage_root" && pwd)"
prior=scripts/replay_inputs/wiki_recurrent_byte_pretraining
support=scripts/replay_inputs/raw_label_support
source=scripts/replay_inputs/wikitext_key_direction_source/source

copy_pinned() {
    local from_root="$1" target="$2" file
    shift 2
    for file in "$@"; do
        git -C "$repository" show "$build_commit:$from_root/$file" > "$target/$file"
    done
}

mkdir "$stage_root"/{fit,train_source,held_source,cache_reference,state_geometry,ordinary_cache,neural_cache,joint_source,joint_fit}
for part in train_source held_source cache_reference state_geometry ordinary_cache neural_cache joint_source joint_fit; do
    cp "$study/$part"/{*.py,worker.sbatch,SOURCE.sha256} "$stage_root/$part/"
done
cp "$study/held_source/plans.json" "$stage_root/held_source/"
cp "$study/train_source/PROTOCOL.md" "$stage_root/train_source/"
cp "$study/held_source/HELD_PROTOCOL.md" "$stage_root/held_source/"
cp "$study/cache_reference/CACHE_PROTOCOL.md" "$stage_root/cache_reference/"
cp "$study/state_geometry/PROTOCOL.md" "$stage_root/state_geometry/"
cp "$study/ordinary_cache/PROTOCOL.md" "$stage_root/ordinary_cache/"
cp "$study/neural_cache/PROTOCOL.md" "$stage_root/neural_cache/"
cp "$study/joint_source/PROTOCOL.md" "$stage_root/joint_source/"
cp "$study/joint_fit/PROTOCOL.md" "$stage_root/joint_fit/"
cp "$study"/{fit_aux.py,worker.sbatch,SOURCE.sha256,FIT_PROTOCOL.md} "$stage_root/fit/"
git -C "$repository" archive "$build_commit" kam | tar -xf - -C "$stage_root/fit"
copy_pinned "$prior" "$stage_root/fit" byte_model.py cue_score.py driver.py
copy_pinned "$support" "$stage_root/fit" raw_base.py panel.py inherited_qk.py
for part in train_source held_source ordinary_cache; do
    copy_pinned "$prior" "$stage_root/$part" audit.py cue_source.py
    copy_pinned "$source" "$stage_root/$part" SOURCE_LOCK_E243.json qualify_e243.py
done
copy_pinned "$prior" "$stage_root/cache_reference" count_model.py
copy_pinned "$prior" "$stage_root/ordinary_cache" count_model.py
cp "$study/held_source/"{plans.json,qualify.py} "$stage_root/ordinary_cache/"
cp "$study/held_source/plans.json" "$stage_root/joint_source/"
copy_pinned "$source" "$stage_root/joint_source" SOURCE_LOCK_E243.json
cp "$study/cache_reference/cache_ref.py" "$stage_root/ordinary_cache/"

for part in fit train_source held_source cache_reference state_geometry ordinary_cache neural_cache joint_source joint_fit; do
    (cd "$stage_root/$part" && shasum -a 256 -c SOURCE.sha256)
done
