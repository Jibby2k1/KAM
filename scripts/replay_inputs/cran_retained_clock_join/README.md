# CRAN retained-release clock qualification

E302 independently paired official CRAN current DESCRIPTION fields with complete retained archive filename listings for the fixed recommended-package roster. All 15 current and archive metadata objects agreed on repeat observation, totaling 60 HTTP 200 requests and 698,398 bytes. The study reserved all 12 earlier pilot packages, used eight predeclared family groups split evenly across roles, and selected one verified representative per family by hash before reading the action log. [Official recommended roster](https://cran.r-project.org/doc/FAQ/R-FAQ.html#Add_002don-packages-from-CRAN)

The same E299 official action body was verified again byte-for-byte before resolving 777 total retained raw keys. One usable action-clock observation was present for 765 keys, 11 lacked a direct publish observation, and one had conflicting observations. All eight current DESCRIPTION publication times fell within the corresponding retained current action-clock bounds. That agreement is a descriptive cross-check and does not certify the historical timezone. [R Core action source](https://svn.r-project.org/R/trunk/src/library/tools/R/CRANtools.R#L776)

| Prospective family role | Certified change | Stable with a positively later higher version | Other |
|---|---:|---:|---:|
| Development | 2 | 0 | One unchanged without the later control, one unresolved |
| Held source | 1 | 3 | Zero |

The registered requirement was two changes and two controlled stable cases per role. Development missed the stable floor and held missed the change floor. The study preserves the joint stop without substituting package families, cutoffs, timezone assumptions, or samples. The selected candidate bank contained 361 archived raw versions plus four current versions in development and 408 archived plus four current in held.

A cutoff choice is returned only when the highest definitely eligible raw version equals the highest possibly eligible raw version. Unknown higher candidates therefore block the choice. Known civil observations were bounded over every UTC offset in the registered −12 h to +14 h range. All classifications describe numeric rank in the frozen retained official snapshot and do not identify actual historical availability, deletion, installation, first publication, or model accuracy. The held role is source qualification only.

## Reproduce

Run the generated matching and cutoff tests with Python 3.11.

```sh
python3 -B fixture_membership_e302.py | cmp - generated-membership-safe.json
python3 -B fixture_join_e302.py | cmp - generated-join-safe.json
python3 -B verify_safe_e302.py \
  --membership native-membership-safe.json \
  --join native-clock-join-safe.json | cmp - verification-safe.json
```

Verify this safe package with `shasum -a 256 -c PACKAGE.sha256`. The original source manifests preserve the restricted native roster digest and can only be fully replayed with owner-local scope and the originally sealed roster. This public-safe package excludes selected package identities, source version strings and timestamps, DCF and HTML bodies, archived code, private wires, individual case labels, and User metadata. No package archives, model inference, or cluster operations entered either stage.
