# E249 fit-only bridge

The independent E249 source lock is `f882e067c5908ce3d5a50f935c8251bfcd9e1664f260426ecefb17eb13439910`. The originating E243 fit runner has SHA-256 `526b8d7357ebd4032d790d7621fdcb7c1f14cc6c615de8379629f3bcb01e20c9`. `FIT_BRIDGE.diff` records the changed source and artifact identities and extra fresh-window admissions. The optimizer loop, timed copy path, three cell operations, frozen config and generated-resource decision are byte-for-byte inherited from E243. The earlier E243 failed source receipt cannot enter this fit, and the exact accepted E243 generated-only receipt may enter as the unchanged physical benchmark. The CPU bridge fixture detects five correct custody stops, including original E243 source identity and removal of the global-uniqueness gate.

Submit only after independently verifying both the E249 source qualification and E243 generated-only timing acceptance and terminal accounting. Prepare a separate allowlisted fit-only directory and output parent without passing any held plan, source archive paths or paper labels. Fit receives the new E249 source receipt and existing E243 GPU receipt with their independent exact hashes. The Slurm array has one L4 per seed, maximum two simultaneous jobs under `uf-dsi`, no Bala compute.

```sh
sbatch /private/e249-fit/e249_fit.sbatch /private/e249-fit /private/E249/fits-v1 "$E249_FIT_STAGE_SHA" \
  /private/E249/fit-only /private/E249/qualification.json "$E249_SOURCE_RECEIPT_SHA" \
  /private/E243/generated-v1/generated-admission.json "$E243_GENERATED_RECEIPT_SHA"
```

Source and preflight custody, fit results and held release stay separate. An independent fit release verifier and held scorer will be needed before any test bytes are reconstructed from the E249 held coordinates.
