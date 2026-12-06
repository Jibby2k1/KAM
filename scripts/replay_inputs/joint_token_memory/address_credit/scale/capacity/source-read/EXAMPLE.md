# What does turning on a geometric read change?

Suppose the lexical path assigns the correct token probability 0.10, the geometric path assigns it 0.20, and the gate gives geometric memory one-quarter of the weight. The model assigns the token 0.125 overall. Turning on the geometric read earns log(0.125 / 0.10) = 0.223 nats. The ratio 0.20 / 0.10 = 2 determines the sign of that improvement.

If the gate moves from 0.25 to 0.50 and the branch ratio moves from 2.0 to 1.4, the new gain is log(1.20) = 0.182 nats. The model listens more but the alternative branch is relatively less helpful. Replacing the gate first gives intermediate gain log(1.50), and replacing the branch ratio first gives log(1.10). Averaging the two replacement orders assigns approximately +0.135 nats to the gate and −0.175 nats to the changed ratio. The contributions sum to −0.041 nats with arithmetic before rounding.

The ratio can change because of either branch. The calculation describes the scalar probabilities after training and does not identify which training updates changed them.

A useful boundary follows from the architecture. If the geometric shortlist misses the target, its branch only retains the capped fraction of the body probability. The lexical path retains at least that much body probability and may add a lexical vote. The geometric mixture therefore cannot improve this target's probability in this case. A hit is necessary for improvement, and it can still lose to a strong lexical branch. The [Lean proof](ReadGain.lean) checks the probability inequality and the exact two-order sum.
