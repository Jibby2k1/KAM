# E344 Phase A metadata-only handoff

The original PROSPECTIVE_E344.md and SOURCE_LOCK_E344.json are unchanged. The stage has made zero live requests and has no diff-body reader.

Run the local generated fixture:

    python3 -B fixture_metadata_e344.py

For one separately authorized owner-local metadata attempt, run the following with a fresh output directory:

    python3 -B metadata_e344.py --output owner-phase-a-v1 --authorization owner-authorized-e344-metadata-only

The sole source is direct verified HTTPS to planet.openstreetmap.org on port 443 and the frozen replication/minute namespace. The runner opens one newest state to bound the original 64 numbered companion files. It scans the registered numbered states in order. Missing, malformed, foreign-sequence or redirected named metadata makes its own lane incomplete. Server failures, explicit denials, rate limits, framing/byte failures or a hard transport timeout stop the entire attempt. No network alternative, repeated request or automatic redirect exists. The parser checks embedded sequence, exact UTC seconds, strictly rising timestamps within a numbered window and mutually disjoint UTC date sets for complete lanes.

Only state-qualified lanes can receive registered size-only HEADs. A missing length, unexpected encoding/transfer, invalid object size or missing diff HEAD ends that lane. A possible future Phase B requires at least three fully sized lanes spanning both roles and within the fixed 48 MiB aggregate size. No metadata failure is repaired by changing sequence, accepting an incomplete lane or dropping a sized lane after an aggregate size miss. The output keeps state, size, total budget and eligibility gates separately recorded.

The transport uses one worker, at least two seconds between starts, 12 seconds hard wall per request and an enforced 1 MiB cap for bytes consumed parsing status, headers, state responses and any chunk framing. The per-response parser caps are 16 KiB for headers and 4 KiB for the simple state-properties file. A full pass can make 129 calls with 256 seconds of minimum start spacing. It reads only state bodies. The encoded sizes reported by successful HEADs are declarations and do not authenticate gzip bytes, payload rights, archive completeness per revision or website first availability.

The public-safe output is aggregate.safe.json. A positive metadata result can write eligible-inventory.owner-only.json, which pins exact joined names, sizes, state clocks and state hashes for a separate scope review. A successful result preserves zero diff-body accesses. Body retrieval, typed revision matching and model work require independent review and remain unperformed.
