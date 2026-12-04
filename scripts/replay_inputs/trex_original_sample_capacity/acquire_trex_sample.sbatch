#!/bin/bash
set -euo pipefail
umask 077

[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
source=$base/kam_trex_original_sample_data_v1
target=$source/T-REx_json_sample.zip
[[ -d "$source" && -O "$source" && ! -L "$source" && $(stat -c %a "$source") == 700 ]]
[[ ! -e "$target" && ! -L "$target" ]]
cd "$stage"
printf '%s  SOURCE.sha256\n' "$1" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
temporary=$(mktemp "$source/.sample.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT
curl --disable --silent --show-error --fail --location --proto '=https' --proto-redir '=https' \
  --connect-timeout 30 --max-time 420 --max-filesize 22121605 --output "$temporary" \
  https://api.figshare.com/v2/file/download/8768701
[[ -f "$temporary" && -O "$temporary" && ! -L "$temporary" && $(stat -c %a "$temporary") == 600 ]]
[[ $(stat -c %s "$temporary") == 22121605 ]]
printf '%s  %s\n' 8edc6c81fb82853ff2a02c49916b4120 "$temporary" | md5sum --strict --quiet -c
ln -- "$temporary" "$target"
sha256sum -- "$target"
