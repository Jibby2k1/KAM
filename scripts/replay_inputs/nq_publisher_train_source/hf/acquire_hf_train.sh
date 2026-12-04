#!/usr/bin/env bash
# Fetch only the exact official HF train prefix, never a held or owner artifact.
set -euo pipefail
umask 077

if [[ $# != 3 || ! $3 =~ ^(6|12|24)$ ]]; then
  printf 'Usage: %s AUTHORITY_JSON OWNER_STAGING_DIRECTORY PREFIX_6_12_OR_24\n' "$0" >&2
  exit 64
fi
script_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
authority=$1
staging=$2
prefix=$3
python_bin=${PYTHON_BIN:-python}
"$python_bin" -B -c 'import os, pathlib, stat, sys
p = pathlib.Path(sys.argv[1]); s = p.lstat()
if not (stat.S_ISDIR(s.st_mode) and s.st_uid == os.geteuid() and not s.st_mode & 0o077):
    raise SystemExit("Expected an ordinary owner-only staging directory")' "$staging"
revision=e8103d566bef4154c2c12b17c6095ec5275840cc
base="https://huggingface.co/datasets/google-research-datasets/natural_questions/resolve/$revision"
members=$("$python_bin" -B "$script_dir/nq_parquet_source.py" --authority "$authority" --acquire-prefix "$prefix")

check_member() {
  local file=$1 bytes=$2 digest=$3
  "$python_bin" -B -c 'from hashlib import file_digest
import os, stat, sys
p, size, expected = sys.argv[1:]; fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
with os.fdopen(fd, "rb") as stream:
    s = os.fstat(stream.fileno())
    if not (stat.S_ISREG(s.st_mode) and s.st_uid == os.geteuid() and not s.st_mode & 0o077
            and s.st_size == int(size) and file_digest(stream, "sha256").hexdigest() == expected):
        raise SystemExit("Publisher member failed compressed size, SHA-256 or owner custody")' "$file" "$bytes" "$digest"
}

download_one() (
  local name=$1 bytes=$2 digest=$3 relative=$4 dest temp
  [[ $name =~ ^train-[0-9]{5}-of-00287\.parquet$ && $relative == "default/$name" && $bytes =~ ^[0-9]+$ && $digest =~ ^[a-f0-9]{64}$ ]]
  dest="$staging/$name"
  if [[ -e $dest || -L $dest ]]; then
    check_member "$dest" "$bytes" "$digest"
  else
    temp=$(mktemp "$staging/.$name.XXXXXXXX")
    trap 'rm -f -- "$temp"' EXIT
    curl --disable --silent --show-error --fail --location --proto '=https' --proto-redir '=https' \
      --connect-timeout 30 --max-time 600 --retry 2 --retry-delay 1 --max-filesize "$bytes" \
      --output "$temp" "$base/$relative?download=true"
    check_member "$temp" "$bytes" "$digest"
    ln -- "$temp" "$dest"
  fi
  printf '%s %s %s\n' "$name" "$bytes" "$digest"
)

wait_pair() {
  local failed=0 child
  for child in "$@"; do
    wait "$child" || failed=1
  done
  return "$failed"
}

active=()
count=0
while IFS=$'\t' read -r name bytes digest relative; do
  download_one "$name" "$bytes" "$digest" "$relative" &
  active+=("$!")
  count=$((count + 1))
  if [[ ${#active[@]} == 2 ]]; then
    wait_pair "${active[@]}"
    active=()
  fi
done <<< "$members"
if [[ ${#active[@]} != 0 ]]; then
  wait_pair "${active[@]}"
fi
[[ $count == "$prefix" ]]
