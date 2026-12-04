#!/bin/bash
set -euo pipefail
umask 077

root=$SLURM_SUBMIT_DIR
cd "$root"
case "${SLURM_ARRAY_TASK_ID-}" in
  0) number=00000; bytes=185560593; digest=348fb27f787e68e1c6389d0fdc3453a41fc66321ec30a2f3c451f1ef82d07c20 ;;
  1) number=00001; bytes=197099510; digest=5be65bc20b859c5ca6041043507fbc8f34224192a70e5e767dcb2876f04468a4 ;;
  3) number=00003; bytes=191104999; digest=4d1df3bea63e9bb567bdf3b87e8955b947f8c6f998bded0840c01bb9a13968bc ;;
  *) exit 64 ;;
esac
revision=e8103d566bef4154c2c12b17c6095ec5275840cc
source="https://huggingface.co/datasets/google-research-datasets/natural_questions/resolve/$revision/dev/validation-$number-of-00007.parquet"
expected="nq-fresh-$number.parquet"

check() {
  [[ -f "$1" && ! -L "$1" && -O "$1" && $(stat -c %s -- "$1") == "$bytes" ]]
  printf '%s  %s\n' "$digest" "$1" | sha256sum --strict --quiet -c
}
if [[ -e "$expected" || -L "$expected" ]]; then
  check "$expected"
else
  work=$(mktemp -p "$root" ".publisher-$number.XXXXXX")
  trap 'rm -f -- "$work"' EXIT
  curl -fsSL --proto '=https' --max-time 300 --retry 2 --output "$work" "$source"
  check "$work"
  ln -- "$work" "$expected"
fi
sha256sum -- "$expected"
