# Estimate a local loss curve from three forward measurements

Suppose the direction of an intervention is fixed. Its amplitude is the signed distance the intervention moves along that direction. We can run the frozen model at amplitudes $-h$, $0$, and $+h$ and measure the same next-token loss each time. Call the three losses $L_-$, $L_0$, and $L_+$.

Fit the local quadratic $q(a)=c+ga+ba^2/2$. At zero, $c=L_0$. Subtract the two symmetric measurements and the quadratic terms cancel. Add them and the linear terms cancel. For $h>0$,

$$
g=\frac{L_+-L_-}{2h},\qquad
b=\frac{L_++L_--2L_0}{h^2}.
$$

For positive $b$, completing the square gives $q(a)-q(-g/b)=b(a+g/b)^2/2$. Therefore the minimum inside a bounded interval is the stationary point clipped to the interval. These identities are exact for a quadratic. When the true model loss is nonlinear, exact forward evaluation at the candidate amplitude can test the approximation. A small or negative fitted curvature is evidence against trusting an unconstrained minimum.

For example, take $h=4$ and the losses $2.44$, $1.60$, and $1.40$ nats. They give $g=-0.13$ and $b=0.04$, so the quadratic minimum occurs at $a=3.25$. At the symmetric probe $a=4$, the measured loss is $1.40$. At $a=3.25$, the fitted curve predicts about $1.39$. The difference between those two points is small enough that it is worth checking with a real forward pass. [Lean proof](AmplitudeSurrogate.lean) · [Axiom audit](AmplitudeSurrogate.audit) · [Interactive example](../demo/results.html#amplitude-surrogate)
