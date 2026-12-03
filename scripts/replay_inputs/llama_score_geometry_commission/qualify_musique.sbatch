#!/bin/bash
set -euo pipefail
umask 077
out=$1
shift
cd "$out"
sha256sum -c --quiet QUALIFICATION_STAGE.sha256
b="/blue/bala1s/$USER"
old="$b/kam_evidence_loss_nov28_v1"
native="$b/kam_nonlinear_natural"
train="$old/musique_ans_v1.0_train.jsonl.gz"
dev="$native/musique_transfer_v1/musique_ans_v1.0_dev.jsonl"
args=()
for file in "$out"/public-reservations/*; do args+=(--reserve "$file"); done
roots=("$old" "$native" "$b/kam_native_flash_placement_dec01_v1"
       "$b/kam_musique_cached_nov28_v1" "$b/kam_pretrained_endpoints_both_v1"
       "$b/kam_pretrained_endpoints_v1")
for root in "${roots[@]}"; do
    test -d "$root"
    while IFS= read -r -d '' file; do
        case "$file" in
            */._*)
                continue
                ;;
            *manifest.json|*manifest.json.gz|*/evidence-train-documents.json|*musique*fixture.json)
                args+=(--reserve "$file")
                ;;
        esac
    done < <(find "$root" -maxdepth 3 -type f -print0)
done
python3 -B qualify_cached_musique.py --train "$train" --dev "$dev" --out "$out" "${args[@]}" "$@"
