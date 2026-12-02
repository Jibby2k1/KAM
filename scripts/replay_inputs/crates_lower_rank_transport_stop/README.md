# E250 identity pass and history transport stop

The prospectively fixed rank pages 2–3 produced 103 canonical crate names and 52 eligible repository/owner components. Calibration and held each received 18 distinct representatives. The canonical roster commitment is `2c2383f88b22dc53ee86e47822f67fe2b01a759a65547d0f59ce3b3718616172`. Six census records lacked an admitted repository form and all associated owner metadata passed.

Attempt 155 was a sparse-index request in history round one. The official endpoint returned HTTP 200 and declared a 671,163-byte text body, above E250's 524,288-byte per-response cap. The collector stopped before consuming that body. The complete receipts comprise 16 census, 103 owner, and 35 first-round history requests, with 2,927,668 body bytes and zero retries. Neither the final owners nor the typed history oracle ran. The source-capacity verdict therefore remains unknown for E250.

The package includes the original frozen program, positive identity receipt, terminal stop and a count-only witness from the private ledger. Verify entirely offline without any capture data.

```sh
bash verify_public.sh
```

An authorized custodian can additionally verify the transport witness against the exact private ledger without opening a release response body.

```sh
python3.11 -B verify_e250.py --private-ledger "$E250_PRIVATE_TRANSPORT_LEDGER"
```

The later E253 protocol is a separate bounded capture. It retains the same source rules and original 512-row limit. It begins with fresh ownership responses and reuses only E250's exact identity roster.
