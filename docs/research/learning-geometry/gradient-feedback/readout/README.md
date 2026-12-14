# Why equal step lengths can give opposite prediction rankings

At the original intervention let $h$ be the uninterrupted minus skipped first moment. After four later updates, subtract only the directly inherited $b^4h$ from the uninterrupted first moment, where $b=0.9$. This leaves current weights, helper, second moment and realized past feedback intact.

The next clipped gradient $g$ is shared. Thus the uninterrupted and expired first moments after update five are

$$
m_5=bm_4+(1-b)g,\qquad
f_5=b(m_4-b^4h)+(1-b)g=m_5-b^5h.
$$

Let $A$ be the shared positive diagonal AdamW scale, including the learning rate, bias corrections and updated second moment. The adaptive weight steps are $u=-Am_5$ and $v=-Af_5=u+Ab^5h$. For nonzero lengths the unique positive scaling that preserves the uninterrupted direction and matches the expired adaptive length is

$$
k=\lVert v\rVert_2/\lVert u\rVert_2,\qquad \ell=-A(km_5)=ku.
$$

Use the global length across decoder coordinates. Scale **after** incorporating the shared fifth gradient. Multiplying $m_4$ by $k$ beforehand would leave the new gradient term unscaled. The control retains $km_5$ as its optimizer state. Later steps can diverge in magnitude and direction.

The common decay step $s=-\eta d w$ is excluded. The squared full lengths differ by

$$
\lVert s+v\rVert^2-\lVert s+\ell\rVert^2=2\langle s,v-\ell\rangle.
$$

## Why an opposing angle cannot determine token loss

![Equal-length moves give opposite rankings when the target score changes sign.](readouts.png)

Choose adaptive carry $T=(21,0)$ and remainder $G=(-16,12)$, so their cosine is $-0.8$. The uninterrupted step $C=T+G=(5,12)$ has length 13. Expiration leaves $G$ with length 20. The length control is $L=(20/13)C$. In this illustration T denotes the component removed from **one adaptive step**. The earlier multi-step parameter decomposition has different components. This example addresses geometric sufficiency only.

For two tokens give the other token score zero and let the correct score be $z$. Its negative log likelihood is $\log(1+\exp(-z))$. Write $x$ for the first coordinate measured from the common post-decay anchor.

| Target score | Expiration loss | Control loss | Lower loss |
| --- | ---: | ---: | --- |
| $x/16$ | 1.3133 | 0.4814 | Control |
| $-x/16$ | 0.3133 | 0.9622 | Expiration |

The angle and both step lengths are identical across the two rows. Only the readout changed. Even perfect information about cancellation in parameter space cannot replace a prediction-level test.

[Finite.lean](Finite.lean) verifies the fifth-step identities, positive length ratio and uniqueness, effect of common decay, geometric example and both strict NLL comparisons in exact real arithmetic. [Finite.log](Finite.log) lists the axioms. Run [verify.sh](verify.sh) with Lean and Mathlib 4.23.0 on the search path. [plot.py](plot.py) checks 500 deterministic numerical cases and renders the figure. No trained-model outcomes enter the example.
