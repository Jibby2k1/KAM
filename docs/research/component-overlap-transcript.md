# When the sources overlap

[Watch the 40-second film](https://www.raulv.dev/KAM/media/component-overlap.mp4) · [Try the interactive version](https://www.raulv.dev/KAM/overlap.html) · [Animation source](overlap_film.py)

Silent lesson with visual descriptions and captions. Duration 39.6 seconds.

## 0–6.8 seconds · Hidden sources

Two streams lead from a decoder and a memory to the words A and B. Either source can produce either word. A gate controls the chance of choosing memory. In this example half of all the words are A and half are B.

> Both sources write half the words. You see A or B, never the source.

## 6.8–18.4 seconds · Fisher information

The decoder gives A a 55% chance and memory gives it a 45% chance. One cell lights up in a grid of 100. The predictors move apart to 90% and 10%, and the filled square grows to 64 cells. The filled fraction measures how much of the gate’s Fisher information survives when we observe the word and the source is hidden.

> A 10-point gap retains 1% of the gate information available from visible source labels.

> The fraction is the gap squared. An 80-point gap retains 64%.

## 18.4–29 seconds · Learning the gate

Two estimates of memory’s share start at 20%. Both use expectation maximization, or EM, with equal frequencies of A and B. After twelve steps the estimate for a 10-point gap has reached 22.3%. The estimate for an 80-point gap has almost reached the 50% target.

> Start at 20%. Estimate who wrote each word, then average those guesses.

> The wider gap lets the gate learn faster from the same 50–50 mix of words.

## 29–39.6 seconds · Local rate

The local EM slope at the 50% target is one minus the squared probability gap. For the 10-point gap the slope is 0.99. For the 80-point gap it is 0.36. These are limiting ratios as the current estimate approaches 50%. The fraction left by an earlier step can differ.

> Near the target, one EM step leaves about 99% or 36% of a small error.

> These local rates assume fixed predictors. Training a network with Adam can behave differently.
