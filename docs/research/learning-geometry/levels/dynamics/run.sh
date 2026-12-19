set -eu
umask 077
run_python() {
 if [ -z "${CPU_RUNNER:-}" ]; then python3 -Bu "$@"
 else bash "$CPU_RUNNER" "$@"
 fi
}
shasum -a 256 -sc LOCK.sha CODE.sha
run_python study.py > train.log
shasum -a 256 CODE.sha *.csv states/*.npz > SCORED.sha
run_python audit.py > audit.log
shasum -a 256 -sc LOCK.sha CODE.sha SCORED.sha
