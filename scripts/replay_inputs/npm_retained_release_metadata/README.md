# Retained npm engine declarations at publication cutoffs

E375 is a documentation-only source prospect. The full npm packument documents a per-version publication clock and a per-version `engines.node` declaration when present. The abbreviated format carries per-version engines and a package-level modification clock and omits the version publication map. The registered comparison selects the latest retained plain stable release before and at an event, then reads its Node range. This can describe declarations across retained releases. The clock dates release publication and cannot date a subsequent edit to a version document. [Official packument formats](https://github.com/npm/registry/blob/main/docs/responses/package-metadata.md) · [npm engines semantics](https://docs.npmjs.com/cli/v11/configuring-npm/package-json/#engines)

The prospect freezes two disjoint eight-project roles, distinct anchor periods, stable declaration and quiet controls, and a floor of six matched pairs across four projects and two UTC quarters in each role. The first possible round is eight named full-metadata requests with a 64 MiB total body cap. The generated fixture checks the exact UTC cutoff rule, tie abstentions, latest-publication order, and strict `node-semver` range membership over 5,859 probe versions. No registry metadata was acquired. Request sizes, retention and native capacity remain unmeasured. [Frozen prospect](PROSPECTIVE_E375.md) · [Role frame](FRAME_E375.json) · [Generated fixture](generated_release_fixture_e375.cjs) · [Release checksums](RELEASE.sha256)

Run the generated check with Node v26.13.1 and supply a local copy of `node-semver` 7.8.5 by absolute path.

```sh
shasum -a 256 -c RELEASE.sha256
node generated_release_fixture_e375.cjs /absolute/path/to/semver
```
