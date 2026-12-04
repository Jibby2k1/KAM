# Stage the fixed source-only 27-member extension

Use a new owner-only code, output and three-member data directory. Keep the original acquisition, census stages and membership directories unchanged. Verify the new prospect and all staged code through a fresh content manifest. The original stage manifests and archived paths below come from the established public execution record. They were not checked remotely while preparing this extension.

| Existing input | Path under `/blue/uf-dsi/$USER` | Authority |
|---|---|---|
| Original code, 24 train Parquets and 13 historical manifests | `kam_nq_publisher_train_hf_v1` | Stage manifest `eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194` |
| Corrected census modules with precedence over acquisition | `kam_nq_publisher_train_hf_census_v2` | Stage manifest `7fcf3e8c1f89060b4f73defa4a97f6c0c5a915edc67cc078cae8476b68bbb845` |
| Archived token geometry helpers with `legacy/` | `kam_nq_upstream_issuer_v1` | Stage manifest `09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db` |
| Original unsealed source-census result | `kam_nq_publisher_train_hf_census_v2/census-54146544/source-capacity.safe.json` | Safe aggregate `46807215fad368efa05cb27ad4eb0ecfa25202a46ad53ab0dc5549619f56ad8f` |
| Prior membership seal and two source-only private memberships | `kam_nq_source_span_confirm_source_v1/sealed-54151946` | Owner seal `812816c563c8aa5073065ab31638759f6741886254c166584dc1f17f045e3261` |
| Prior private membership key | `kam_nq_source_span_confirm_source_v1/membership-key.bin` | Domain-separated hash read from the owner seal |
| Named supplemental reservations | `kam_nq_publisher_train_history_v1/projection-54141634/extra-history.private.json` | Ledger `15e72f002db7dad9e780d31f62d872105d46a5953117288551c4c94212aa0d5b` |

Use the original CPU Python environment and place the new code first, then the original correction, acquisition, acquisition `hf`, archived issuer and archived `legacy` on `PYTHONPATH`. Authenticate each archived manifest and its listed bytes first. Use the original tokenizer at `/blue/bala1s/$USER/kam_llama3_factorial_v1`. This stage does not load model weights.

Before acquisition, run the invented fixture and obtain the exact three-object allowlist. The metadata command reads only the already authenticated registry, and provides canonical filename, size, SHA-256 and relative HTTPS path. Use those records with the original HTTPS, exact byte/digest and owner-custody download guards in a separate acquisition job. Do not copy the old 24 files and do not symlink them into the new directory.

```sh
python -B -W error fixture_prefix27_capacity.py
python -B -W error prefix27_capacity.py --authority "$authority" --list-next-members
```

Once all three files verify, run the source-only census on a CPU allocation with the old offline environment.

```sh
python -B -W error prefix27_capacity.py \
  --prospect PROSPECT.md \
  --prospect-sha256 bf7bbab06c8d0a24ddcd00601988d4e6566b851407d628e54f7e95df72a134be \
  --authority "$authority" --old-shards "$acquisition/shards" \
  --new-shards "$extension_shards" --nq-manifests "$acquisition/manifests" \
  --extra-ledger "$extra_history" --old-capacity "$old_capacity" \
  --old-seal-dir "$old_owner_seal" --old-key "$old_owner_key" \
  --tokenizer-root "$tokenizer" --out "$extension_outputs/prefix27-capacity.safe.json"
```

The fixture compares the reconstructed old subtree against the actual old algorithm on invented rows. It also creates previously ineligible row links across the new members, checks whole-component exclusion and confirms only one rendering per required row. The new driver validates both prior HMAC memberships, builds both graph scopes in memory, and creates a single aggregate. Whole row inputs, exact identities, fresh role membership and worker token wires are not exported. A future role or a change to which historical identities are reserved requires a separate prospect and source admission.
