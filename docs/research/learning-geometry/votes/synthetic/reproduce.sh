#!/usr/bin/env bash
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp "$here"/*.py "$tmp/"
cd "$tmp"
mkdir fits cal held
run() {
 if [ -n "${CPU_RUNNER:-}" ];then bash "$CPU_RUNNER" "$@"
 else python3 -Bu "$@"
 fi
}
run fixture.py
shasum -a 256 *.py >LOCK.sha
run train.py >train.log
run calibrate.py >calibrate.log
run score.py >score.log
run reduce.py
for f in summary.csv decisions.csv;do
 run - "$here/$f" "$f" <<'PY'
import csv,sys,math
with open(sys.argv[1]) as f,open(sys.argv[2]) as g:
 for row,(a,b) in enumerate(zip(csv.reader(f),csv.reader(g),strict=True)):
  for x,y in zip(a,b,strict=True):
   if x!=y and not math.isclose(float(x),float(y),abs_tol=1e-7,rel_tol=0):raise ValueError((row,x,y))
 print('Verified',row,'rows of',sys.argv[2])
PY
done
