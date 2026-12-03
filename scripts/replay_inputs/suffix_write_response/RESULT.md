# A matched-dose direction exposes limited response in the frozen KAM suffix

At the same early KAM head and realized write magnitude, an answer-directed perturbation gives a much larger finite response than the native radial direction. On 128 new mirrored families, the projected-gradient direction gives **+0.05082 [0.04802, 0.05375] logits** of odd response, and the corresponding radial direction gives **+0.00138 [−0.00023, 0.00303]**. The difference is **+0.04944 [0.04652, 0.05251]**. Both the control response and its advantage stay below the prespecified +0.10-logit threshold. The native radial odd response falls inside the prespecified ±0.10 interval. This excludes practical headroom under the registered same-dose diagnostic.

## What the comparison measures

Each of the three frozen radial checkpoints uses its earlier selected first-block site. From the same represented forward-KL refit recipient \(x\), evaluate both signs of a post-OV displacement \(u\). The odd response \((F(x+u)-F(x-u))/2\) measures signed contrast across the two outcomes. The even response \((F(x+u)+F(x-u))/2-F(x)\) measures finite bending around the refit.

The radial displacement comes from the realized native-minus-refit write. The control deliberately uses the task target to find the unit steepest local direction available in the selected head output span. The original refit runner-up remains fixed as the foil. Both directions are realized at the magnitude of the radial write, with the same mask and off-site rows and the subsequent blocks continued normally. This measures the sensitivity of the frozen computation to an available direction. It supplies no learned answer policy. [Frozen protocol](PROSPECTIVE_E707.md) · [Lean derivative and represented-endpoint scope](formal/README.md)

## Held measurements

| Direction or difference | Mean odd margin | Adjusted interval |
| --- | ---: | --- |
| Native radial | +0.00138 | [−0.00023, 0.00303] |
| Label-assisted projected gradient | +0.05082 | [0.04802, 0.05375] |
| Projected gradient minus radial | +0.04944 | [0.04652, 0.05251] |

The eligible both-world counts are **93, 83 and 90** by seed, above the floor of 48 in each. Each interval gives the seeds equal weight after taking their own eligible means. The three intervals use a Bonferroni adjustment and 20,000 common whole-family draws. All ten signed direction pairs pass physical checks on every assessment view in each model. This includes a 1% realized norm tolerance, 0.9999 signed alignment and 1% midpoint tolerance. Native probability replay is bitwise. The projected gradient is nonzero in every assessment view.

With the strongest rival recomputed at each endpoint, descriptive odd means are +0.00139 for radial and +0.05040 for the gradient control. Their finite even means are −0.00010 and −0.00068. The eight fixed orthonormal probes have mean within-world odd RMS 0.01249 logits. A probe panel describes its tested directions at this dose. The Lean examples show why it cannot bound every nonlinear off-axis response. [Pooled outcomes and physical checks](assessment.safe.json)

The larger direction shows measurable suffix sensitivity at this cut, alongside weak alignment of the native radial direction. The observed strong direction remains small in absolute terms at the native dose. A scaled signed replay can test whether larger doses increase this difference and whether the response is proportional over that range. No finite result here excludes a stronger untested nonlinear direction.

## HiPerGator receipts

One Joel RTX PRO 6000 ran the 32-family commissioning job 53980097 and held job 53980383. Source-local job 53980384 authenticated the physical packet and independently regenerated targets to produce the pooled grade. This scoped scientific control uses those targets in memory on HiPerGator. No per-view prompt, label, gradient or logits left HiPerGator. Original pooled SHA-256 b6d615287b7d222d9b18ab209c14a716652929fd155f620b6f1dc03a65c3c207.
