#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SCORE.sha256
exec bash head.sbatch "$1" held
