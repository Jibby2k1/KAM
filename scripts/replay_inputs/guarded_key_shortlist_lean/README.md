# Certify a fixed attention shortlist after changing key directions

Split a fixed causal attention row into a nonempty kept group and an omitted group. Let \(r\) be the original omitted-to-kept exponential weight ratio. Suppose every retained score moves by at least \(\ell\), and every omitted score moves by at most \(u\). The new odds are at most \(z=e^{u-\ell}r\), and the new omitted mass is at most \(z/(1+z)\). For disjoint groups, setting the retained score shift to \(\ell\) and the omitted shift to \(u\) makes the odds bound exact. A uniform shift cancels.

The bound composes with the norm-restored gate. Use the query norm after absorbing the ordinary attention score scale into the query. If \(R_K\) and \(R_D\) bound the original-to-target key displacement in the kept and dropped groups, and \(t\) is the gate scalar, a sufficient exponent is \(2|t|\|q\|(R_K+R_D)\). This certificate fixes the query and keys' causal eligibility. It permits different key movements in both groups.

For example, with 6% omitted mass before the change, the original odds are \(0.06/0.94\). With \(u-\ell=0.4\), the new odds are at most about 0.0952, or about 8.70% omitted mass. To certify a mass cap \(\eta<1\), compare the upper odds directly with \(\eta/(1-\eta)\). When values are fixed, the deviation of the renormalized kept read from the full new read is exactly the omitted mass times the distance between the two groups' normalized value reads. A known bound on that distance turns the mass certificate into a read-error certificate.

The generated CPU fixture checks 768 rows and four group shifts that attain the general envelope. An omitted-mass cap of 0.10 certifies 110 generated rows. The gap between the bound and realized mass exceeds 0.10 in 544 rows. The generated rate illustrates the conservatism of the norm bound. System use would require available reference odds or a valid upper bound, a cheaper way to certify key movement, and separate floating-point audit and measured latency. The proof concerns one real-valued read with fixed query and support.

On a previously tested pretrained SmolLM2 workload, a different compact moment bound certified zero rows while exact evaluation found 95% retention on 39.40%. That result motivates checking coverage alongside mathematical validity. [Earlier native retained-mass certificate](../../../docs/research/PRETRAINED_MASS_CERTIFICATE.md)

```sh
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake
```

[Lean source](GuardedKeyShortlist.lean) · [Axiom audit](lean-audit.txt) · [Generated replay](generated_shortlist_fixture.py) · [Fixture receipt](generated-shortlist.json)
