# E714 independent dose-response scorer

The scorer is a pure NumPy function. The owner runner authenticates the exact source role, three trained checkpoints, sites, physical worker, score tape, and technical receipts before invoking it. The scorer imports no physical worker, weights, source reader, custody keys, or target loader. Return only the aggregate JSON.

```python
from summary_e714 import DIAGNOSTICS, summarize

result = summarize(
    targets, logits, geometry_ok, verified_diagnostics,
    realized_post_ov_norm=realized_post_ov_norm,
    native_radial_ov_norm=native_radial_ov_norm,
    runner_up=runner_up,
    gradient_valid=gradient_valid,
    direction_ok=direction_ok,
)
```

`verified_diagnostics` follows exactly the fields exported as `DIAGNOSTICS`. Each positive Boolean is the owner's attestation after its check. The module verifies its exact schema and cannot establish provenance from those values alone.

| Argument | Exact dtype and shape |
| --- | --- |
| `targets` | `<i8[128,2,2]`, family × world × (subject, payload), original +71 modulo 128 payload mirror |
| `logits` | `<f4[3,18,128,2,192]`, seed × arm × family × world × vocabulary in inherited subject then payload order |
| `geometry_ok`, `gradient_valid` | `bool[3,128,2]`, label-free base and defined projected gradient |
| `runner_up` | `<i8[3,128,2]`, payload-local strongest nontarget from refit, ordinal-minimum ties |
| `direction_ok` | `bool[3,4,2,128,2]`, seed × dose × direction × family × world |
| `realized_post_ov_norm` | `<f8[3,4,2,128,2,2]`, same axes plus minus then plus, actual post-OV L2 norms |
| `native_radial_ov_norm` | `<f8[3,128,2]`, observed 1× native radial positive L2 norm |

Seed order is 791513, 791543, 791553. Arm order starts with refit and native, then dose, direction and sign with sign fastest. Dose is ½, 1, 2, 4. Direction is radial then projected gradient. Sign is minus then plus. In particular, physical arm 7 is the independent original native positive endpoint. The scorer rechecks native logit and norm words, exact invalid-pair fallback, recomputed relative norm errors, fixed rival ordinal, original targets and mirrored layout. Owner verification remains required for residual orientation, matching midpoint, unedited states, the label-free geometry tests, and artifact identity.

For every seed use only the common families passing the label-free base, defined gradient and both physical direction gates at both 1× and 4× in both worlds. Average mirrored worlds, then families within each seed, then the three fixed seeds equally. Require at least 48 eligible families per seed for the primary intervals. Use 20,000 PCG64 multinomial draws of the full 128 families, seed 714119, with the same counts on all models and effects. Recompute each seed denominator in every draw. The four simultaneous percentile intervals use inverted-CDF probabilities .00625 and .99375. A zero eligible denominator stops inference.

The primary outcome order is gradient 4× odd, gradient minus radial 4× odd, radial 4× odd, gradient 4× odd / 4 minus gradient 1× odd. The main large-response verdict needs both required lower confidence limits strictly above +.10 logits. The separate radial equivalence interval must lie strictly inside ±.10. The separate proportionality interval must lie strictly inside ±.01 after dose normalization. An equivalence miss leaves that property unresolved. An upper bound strictly below +.10 on either required large-response effect excludes the registered practical response condition.

The four-dose curve is also reported on one fixed all-four-dose subset. Its point estimates have descriptive scope. A second curve gives per-dose availability within the primary cohort. For actual issued endpoints the odd part is half the signed endpoint difference and the even part is endpoint average minus refit. Even terms are finite midpoint effects and may include represented midpoint displacement. The fixed competitor yields the smooth target margin. The strongest-rival summaries recompute the actual best rival in each arm. The projected direction uses the owner target at a frozen receiver. Proportionality of the pooled response across two tested radii permits nonlinear or heterogeneous individual rows.

Run the generated fixed-shape test with Python 3.11 and NumPy. The detached replay needs only these files. The optional physical source argument parses the exact arm declarations through Python AST and never imports the worker.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B fixture_e714.py
OPENBLAS_NUM_THREADS=1 python3 -B fixture_e714.py --physical-source ../physical/physical_e714.py
shasum -a 256 -c E714_SCORING.sha256
```
