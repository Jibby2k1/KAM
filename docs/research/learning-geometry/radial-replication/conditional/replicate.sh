set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
for i in 0 1 2 3; do "$1" control.py "$i" & done
wait
test "$(ls replay*.npz|wc -l)" -eq 32
