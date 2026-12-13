# A finite-age schedule for an Adam second-moment intervention

The direct effect of shrinking Adam's squared-gradient memory fades as new gradients arrive. A scalar schedule can imitate a specific prediction of this mechanism without reading future gradients, reference trajectories or evaluation labels. It cannot in general reproduce Adam's direction or even its realized step length.

## Exact statement on a common gradient tape

Let T updates precede the intervention. In one coordinate let v₀ ≥ 0 be the raw ordinary second moment just before the next gradient enters. The intervention replaces it by av₀, with a = 0.0196 = (7/50)². On both arms let β = 0.95. Count t from the intervention, so the intervention update itself has t = 1. If both receive the same post-clipping gradients then

    vₜ = β vₜ₋₁ + (1−β) gₜ²
    v′ₜ = vₜ − (1−a) βᵗ v₀
    a vₜ ≤ v′ₜ ≤ vₜ.

The new squared gradient cancels on subtraction. Its nonnegativity bounds the inherited fraction. Divide both moments by c = 1−β^(T+t) > 0 for bias correction. When the first-moment states and clocks also agree, the edited adaptive update in each coordinate equals its ordinary counterpart multiplied by

    f = (√(vₜ/c)+ε) / (√(v′ₜ/c)+ε),     1 ≤ f ≤ 50/7.

The bound holds with ε > 0 even at zero power. Zero first moment means zero update on both sides. A ratio of two zero updates is undefined. For ε = 0 require positive denominators. The upper endpoint occurs for positive inherited power and no innovation at zero epsilon. Positive epsilon pulls the multiplier toward one.

### Length and angle

Write x for the ordinary adaptive displacement and yᵢ = fᵢxᵢ. The learning rate is common and weight decay excluded. For K = 50/7,

    ‖x‖ ≤ ‖y‖ ≤ K ‖x‖
    cos(x,y) ≥ 2√K/(K+1) ≈ 0.656431   for x ≠ 0.

To see why, expand (fᵢ−1)(K−fᵢ) ≥ 0, multiply by xᵢ² and sum. This gives (K+1)⟨x,y⟩ ≥ K‖x‖² + ‖y‖². The arithmetic-geometric mean bound finishes the proof. The cosine bound is sharp for diagonal factors in [1,K], as x = (√K,1), f = (1,K) show. Attainment by a trained Adam trajectory is a separate question.

## Predicting a scalar factor before training

Assume a constant expected squared input μ = σ² > 0 at each step, starting from zero raw moments. No independence assumption is needed for the expectation recursion. Lean proves the result for finite weighted paths with the stipulated second moments. The ordinary expected incoming power is (1−β^T)μ. The mean bias-corrected powers after t updates are μ and ρμ, where

    ρ = 1 − (1−a) βᵗ (1−β^T) / (1−β^(T+t)).
    f_proxy(ε) = (σ+ε)/(σ√ρ+ε)
    G = f_proxy(0) = 1/√ρ.

The factor 1−β^T accounts for incomplete history. Bias correction cancels in a ratio at ε = 0, but the history age still matters. At fixed T, ρ lies between a and one and increases weakly in t. Thus G decreases toward one. Finite ε makes small-power coordinates behave differently.

**The formula uses a ratio of mean powers.** For example, take T = 1, a first squared gradient equal to 1, and the next squared gradient equally likely 0 or 2. Both steps have expected power one. At t = 1 the ordinary raw powers are .0475 and .1475. The edited powers are .000931 and .100931. At ε = 0 the mean coordinate multiplier is about 4.176, while G is about 1.384. Neither determines the expected norm ratio of the whole update.

## Mapping to the scalar intervention

The [experiment](schedule.py) leaves Adam's slots intact. Its first step k is ordinary in every arm. With T = k−1 and lag j, use t = j+1. The analytic lag-zero value is **skipped**. Apply G at lags 1 through 31 to each branch's own proposed adaptive displacement relative to its decayed origin. This preserves the current proposal direction in real arithmetic. Future proposals can change.

| k | Lag 0 applied | Lag 1 | Lag 4 | Lag 16 | Lag 31 | Constant RMS |
|---|---:|---:|---:|---:|---:|---:|
| 33 | 1 | 2.7172 | 1.8882 | 1.2497 | 1.0905 | 1.4539 |
| 65 | 1 | 2.9045 | 2.0080 | 1.2919 | 1.1071 | 1.5217 |
| 97 | 1 | 2.9384 | 2.0301 | 1.2999 | 1.1103 | 1.5343 |

The constant control r matches the root mean square of the 31 multipliers. The reversed control uses the same list in reverse. Even with a fixed tape of native proposal lengths Lⱼ, equal multiplier energy need not match squared movement. For any d,

    Σ (GⱼLⱼ)² − Σ (rLⱼ)² = Σ (Gⱼ²−r²)(Lⱼ²−d).

Setting d to the mean squared proposal length identifies the difference as a covariance times the number of steps. Exchanging two multipliers a,b on lengths x,y changes energy by (a²−b²)(x²−y²). In training even the native lengths differ once parameters diverge. A contrast between these rules measures a schedule policy.

## Scope and verification

If continuation gradients differ, the raw second-moment difference also contains the moving average of g′²−g². The first moment can differ too. The exact common-tape direction and norm guarantees do not apply across such diverged histories. The [prior feedback identity](History.lean) describes this extra term. These mathematical results do not certify a learning benefit, calibration, stationarity, floating-point displacement or source transfer.

[Schedule.lean](Schedule.lean) and [audit.log](audit.log) cover 15 new statements and 15 imported checks with warnings as errors and only propext, Classical.choice and Quot.sound. Run `sh proof.sh` under Lean and Mathlib 4.23.0. [verify.py](verify.py) separately uses rational recurrences to check all 480 entries of the pinned study schedule, including both identity rows, the reversed and constant controls and the lag-zero exception. Run `python3 -B verify.py` with NumPy. [Numerical output](verify.log).

## What we measured

* [Compare predicted and observed step lengths](profile.md)
* [Copy only the lengths into an ordinary optimizer](transplant.md)
* [Measure how the effect changes across sources](source.md)
* [Check which probability changes survive calibration](competition.md)
* [Work through the exact rank and probability identity](../rank-cost/README.md)

The analytic approximation describes an idealized moment response. The empirical comparisons in these links use actual saved paths. Copying a path requires another training run.
