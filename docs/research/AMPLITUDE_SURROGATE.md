# Estimate a local loss curve from three forward measurements

Suppose the direction of an intervention is fixed. Its amplitude is the signed distance the intervention moves along that direction. We can run the frozen model at amplitudes $-h$, $0$, and $+h$ and measure the same next-token loss each time. Call the three losses $L_-$, $L_0$, and $L_+$.

Fit the local quadratic $q(a)=c+ga+ba^2/2$. At zero, $c=L_0$. Subtract the two symmetric measurements and the quadratic terms cancel. Add them and the linear terms cancel. For $h>0$,

$$
g=\frac{L_+-L_-}{2h},\qquad
b=\frac{L_++L_--2L_0}{h^2}.
$$

For positive $b$, completing the square gives $q(a)-q(-g/b)=b(a+g/b)^2/2$. Therefore the minimum inside a bounded interval is the stationary point clipped to the interval. These identities are exact for a quadratic. When the true model loss is nonlinear, exact forward evaluation at the candidate amplitude can test the approximation. A small or negative fitted curvature is evidence against trusting an unconstrained minimum.

For example, take $h=4$ and the losses $2.44$, $1.60$, and $1.40$ nats. They give $g=-0.13$ and $b=0.04$, so the quadratic minimum occurs at $a=3.25$. At the symmetric probe $a=4$, the measured loss is $1.40$. At $a=3.25$, the fitted curve predicts about $1.39$. The difference between those two points is small enough that it is worth checking with a real forward pass. [Lean proof](AmplitudeSurrogate.lean) · [Axiom audit](AmplitudeSurrogate.audit) · [Interactive example](../demo/results.html#amplitude-surrogate)

## Two positions can need opposite doses

Suppose two positions have independent quadratic losses with slopes $g_1$ and $g_2$ and the same positive curvature $b$. The optimal shared dose is $-(g_1+g_2)/(2b)$. The optimal separate doses are $-g_1/b$ and $-g_2/b$. Substitution gives the reduction in total loss from allowing separate doses.

$$
L_{\mathrm{shared}}-L_{\mathrm{separate}}=\frac{(g_1-g_2)^2}{4b}.
$$

For $g_1=1$, $g_2=-1$, and $b=1$, the shared slope cancels. The best shared dose is zero. Doses $(-1,1)$ lower the total loss by one. The dashed line shows every shared choice in the two-dimensional dose space.

![A loss contour with the best shared choice at the origin and the best free choice at doses minus one and one](../demo/local-amplitude-surrogate.png)

The exact identity assumes separable loss, equal positive curvature and unconstrained doses. It explains how averaging can hide opposing responses. A model still needs to infer the useful dose from information available at prediction time. Simultaneous edits in an actual attention model can interact, so the toy reduction does not give a bound on neural-model loss. [Lean proof](LocalAmplitude.lean) · [Axiom audit](LocalAmplitude.audit)

## When the correct sign still calls for zero dose

Let the losses at doses $-h$, $0$, and $+h$ be $L_-$, $L_0$, and $L_+$. Choosing the better of the two signed doses improves on zero exactly when

$$
|L_+-L_-| > L_++L_--2L_0 .
$$

The left side measures how much the outcomes distinguish the two signed edits. The right side measures their combined cost relative to zero. This comparison is exact for any three measured losses. For a quadratic with curvature $b$ and slope $g$, the condition reduces to $|g|>bh/2$ when $h>0$.

If an estimated slope $\hat g$ has absolute error at most $\varepsilon$, then the stronger gate $|\hat g|>bh/2+\varepsilon$ suffices for the quadratic loss to decrease when dosing against the estimated slope. For example, with $b=0.1$, $h=4$, and $g=0.1$, dose $-4$ is better than $+4$. It still raises loss by $0.4$ compared with zero. This is why held sign accuracy and the actual loss change need separate measurements. The neural-network application would require measured dose responses or an independently verified error and curvature bound. [Lean proof](SafeDose.lean) · [Axiom audit](SafeDose.audit)
