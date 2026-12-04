# WikiSQL query-head specialization

Blocks 9–12 have a replicated effect on an independent part of WikiSQL. This branch measures which query heads could account for that effect, then asks whether the selected locations matter causally on a separate cohort. [Held layer result](../../../../docs/research/WIKISQL_HELD_HALF_BAND.md) · [Frozen head design](PROSPECTIVE.md)

The first worker uses the original blind development source. On each fit, it replays stock Flash, measures each head’s projected evidence contribution on the registered receiver rows, and computes the two-head displacement before and after projection. The probe never enters the reader. The native canary checks exact archived output before the three stock geometry runs. The geometry worker and selector do not require an owner orientation file.

```sh
gpu=(--partition=hpg-rtx6000 --gres=gpu:rtx_pro_6000:1 --cpus-per-task=4 --mem=48G)
canary=$(sbatch --parsable "${gpu[@]}" --account=uf-dsi --qos=uf-dsi --time=00:05:00 \
  head_geometry.sbatch "$STAGE" canary)
sbatch "${gpu[@]}" --account=uf-sps --qos=uf-sps --time=00:12:00 \
  --array=0-2%2 --dependency="afterok:$canary" head_geometry.sbatch "$STAGE" full
```

Use the original evidence and model authority bundles recorded by the launcher. Before selecting masks, record independent SHA-256 checksums for the canary and all three safe stock reports and verify their corresponding Slurm allocations. Run `reduce_head_geometry.py` with those paths, digest pins and job IDs. Its candidate masks and balance checks describe development geometry. Use the separate causal protocol to test any selected mask on fresh tables.

Add `--pair-geometry-out FILE` for the descriptive comparison between the nominated pairs and those with the largest joint projected write. The original selection uses the same rule and produces the same receipt. [Frozen pair diagnostic](PAIR_GEOMETRY_DIAGNOSTIC.md)

The generated fixtures check exact untouched query-head words under grouped-query attention, projected pair norms against explicit output projection, all 6,561 same-group sibling masks against an independent enumeration, and a constructed pair whose strongest individual writes cancel. [Read splice](head_cut.py) · [Geometry worker](run_head_geometry.py) · [Deterministic selector](select_head_masks.py)
