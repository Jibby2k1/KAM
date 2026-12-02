# RubyGems publication-cutoff commissioning

The initial E378 requests reached all eight named targets and stopped on the representation-digest format before verification or projection. E381 was a separate round on the same exact request plan. It admitted the quoted SHA-256 form and retained full-body verification. All eight responses used the quoted form for both digest headers. Both parsers agreed on all **446,165 verified body bytes**, projecting **1,356 plain retained versions**. [Initial transport stop](E378_COMMISSIONING_STOP.safe.json) · [Commissioning result](commissioning-e381.safe.json) · [Digest-format repair](PROSPECTIVE_E381.md)

The census found **14 eligible declaration changes** and **178 stable-declaration transitions**. Exact cadence, distance and release non-reuse matching left **4 independent change/control pairs** against the frozen minimum of **6**. The pairs covered three projects and both fixed strata, with two anchors in 2020 and one each in 2021 and 2022. Commissioning stopped on source capacity and subsequent roles stayed closed. [Frozen census and cutoff rules](PROSPECTIVE_E378.md) · [Exact frame](FRAME_E378.json)

The Compact Index clock orders retained default-platform releases at whole-second precision. Yanked rows are omitted. The measured result concerns match capacity in this fixed source frame. The released receipts contain counts and commitments. Version-level projections stay in owner custody. [Compact Index format](https://guides.rubygems.org/rubygems-org-compact-index-api/)

Replay generated checks with Python 3 and Ruby with RubyGems. The plan command prints the pinned request commitments offline.

```sh
shasum -a 256 -c RELEASE.sha256
shasum -a 256 -c E381_STAGE.sha256
python3 -B fixture_e381.py
python3 -B stage_e381.py plan | cmp - COMMISSIONING_PLAN_E381.safe.json
```
