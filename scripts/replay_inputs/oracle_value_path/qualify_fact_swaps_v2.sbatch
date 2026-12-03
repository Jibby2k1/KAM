#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$1
cd "$work"
test "$(stat -c %a .)" = 700
sha256sum --quiet -c FACT_SWAP_V2_STAGE.sha256
b="/blue/bala1s/$USER"
d="/blue/uf-dsi/$USER"
fit="$d/kam_cross_source_2wiki_publisher_v2"
musique="$d/kam_rare_attention_musique_qualify_v5"
evidence="$b/kam_evidence_loss_nov28_v1"
binding="$b/kam_evidence_binding_nov30_v1/frozen"
natural="$b/kam_nonlinear_natural"
env="$d/venvs/kam/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -m 700 qualified
"$env" -B oracle_value_path/fixture_fact_swaps_v2.py
exec "$env" -B oracle_value_path/qualify_fact_swaps_v2.py \
    --source "$fit/2wiki-train.parquet" \
    --tokenizer "$b/kam_llama3_factorial_v1/model/tokenizer.json" \
    --oracle-dir "$evidence/direct-route-position" \
    --oracle-parent "$evidence/direct-route-holdout/twowiki-manifest.json" \
    --oracle-publisher "$natural/cross_dataset_wikipedia_v1/twowiki.parquet" \
    --reserve "$fit/prior-ids-plus-2wiki.txt" \
    --reserve "$b/kam_native_latent_routes_nov30_v1/route-manifest.json" \
    --reserve "$binding/binding-manifest.json" \
    --reserve "$evidence/twowiki-archive-reservations.json.gz" \
    --reserve-role "$fit/fit.private.json" \
    --reserve-role "$musique/development.private.json" \
    --reserve-role "$musique/held.private.json" \
    --counts 32 12 48 --min-families 2 --out "$work/qualified"
