import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact secant moments on an equally spaced grid under a shared phase. -/

namespace KAM.UniformQuantizedSecant

/-- Total distance of signed endpoints, measured in grid bins. -/
noncomputable def spread (v δ t : ℝ) : ℝ := 2 * t * |v| / δ

noncomputable def scale (δ t : ℝ) : ℝ := δ / (2 * t)

noncomputable def signedScale (v δ t : ℝ) : ℝ := if v < 0 then -scale δ t else scale δ t

/-- Two consecutive integer counts with fractional-part mixture weights.
    The lower endpoint phase is common to both quantized endpoints. -/
noncomputable def moment (v δ t : ℝ) (order : ℕ) : ℝ :=
  let d := spread v δ t
  let n : ℝ := ↑⌊d⌋
  let r := Int.fract d
  let a := signedScale v δ t
  (1 - r) * (a*n)^order + r * (a*(n+1))^order

/-- For a unit lower-endpoint phase, a single shared phase is enough to
    determine which of the two consecutive integer crossings occurs. -/
theorem real_phase_crossings (d u : ℝ) (lower : 0 ≤ u) (upper : u < 1) :
    ⌊u + d⌋ - ⌊u⌋ = ⌊d⌋ + (if u + Int.fract d < 1 then 0 else 1) := by
  have hu : ⌊u⌋ = 0 := Int.floor_eq_zero_iff.mpr ⟨lower,upper⟩
  have hd : u + d = (u + Int.fract d) + (⌊d⌋ : ℝ) := by unfold Int.fract; ring
  have low : 0 ≤ u + Int.fract d := add_nonneg lower (Int.fract_nonneg d)
  have high : u + Int.fract d < 2 := by linarith [Int.fract_lt_one d]
  rw [hu,sub_zero,hd,Int.floor_add_intCast]
  by_cases h : u + Int.fract d < 1
  · have h0 : ⌊u + Int.fract d⌋ = 0 := Int.floor_eq_zero_iff.mpr ⟨low,h⟩
    rw [if_pos h,h0,zero_add,add_zero]
  · have h1 : ⌊u + Int.fract d⌋ = 1 := Int.floor_eq_iff.mpr ⟨by exact_mod_cast le_of_not_gt h,by norm_num; exact high⟩
    rw [if_neg h,h1,add_comm]

/-- Discrete shared phases give exactly the same quotient/remainder crossing. -/
theorem finite_tick_crossings (width distance phase : ℕ) (pos : 0 < width) (in_range : phase < width) :
    (phase + distance) / width = distance / width +
      (if width ≤ phase + distance % width then 1 else 0) := by
  have rest_lt := Nat.mod_lt distance pos
  have move : phase + distance = (phase + distance % width) + width * (distance / width) := by
    have decomposition := Nat.mod_add_div distance width
    omega
  conv => lhs; rw [move]
  rw [Nat.add_mul_div_left _ _ pos]
  by_cases h : width ≤ phase + distance % width
  · have h1 : (phase + distance % width) / width = 1 := by
      apply Nat.le_antisymm
      · have below := (Nat.div_lt_iff_lt_mul pos).2 (show phase + distance % width < 2*width by omega)
        omega
      · exact (Nat.le_div_iff_mul_le pos).2 (by simpa only [one_mul] using h)
    rw [if_pos h,h1,Nat.add_comm]
  · rw [if_neg h,Nat.div_eq_of_lt (lt_of_not_ge h),zero_add,add_zero]

/-- Among all distinct phase ticks, exactly the remainder many give the
    higher crossing count. The interval includes the exact boundary tick. -/
theorem finite_high_phase_count (width distance : ℕ) (pos : 0 < width) :
    ((Finset.range width).filter (fun phase => width ≤ phase + distance % width)).card = distance % width := by
  have rlt := Nat.mod_lt distance pos
  have same : (Finset.range width).filter (fun phase => width ≤ phase + distance % width) =
      Finset.Ico (width - distance % width) width := by
    ext phase
    simp only [Finset.mem_filter,Finset.mem_range,Finset.mem_Ico]
    omega
  rw [same,Nat.card_Ico]
  omega

/-- The premise's two weights are valid probabilities at every phase spread. -/
theorem mixture_weights (d : ℝ) : 0 ≤ 1 - Int.fract d ∧ 0 ≤ Int.fract d ∧
    (1 - Int.fract d) + Int.fract d = 1 := by
  refine ⟨by linarith [Int.fract_lt_one d], Int.fract_nonneg d, ?_⟩
  ring

private theorem factored_spread (v δ t : ℝ) (delta : 0 < δ) (time : 0 < t) :
    scale δ t * spread v δ t = |v| := by
  unfold scale spread
  field_simp [ne_of_gt delta,ne_of_gt time]

private theorem signed_factored_spread (v δ t : ℝ) (delta : 0 < δ) (time : 0 < t) :
    signedScale v δ t * spread v δ t = v := by
  unfold signedScale
  by_cases h : v < 0
  · rw [if_pos h,neg_mul,factored_spread v δ t delta time,abs_of_neg h,neg_neg]
  · rw [if_neg h,factored_spread v δ t delta time,abs_of_nonneg (le_of_not_gt h)]

private theorem sign_does_not_change_square (v δ t : ℝ) : signedScale v δ t ^ 2 = scale δ t ^ 2 := by
  unfold signedScale
  split <;> ring

private theorem floor_plus_fract (d : ℝ) : (⌊d⌋ : ℝ) + Int.fract d = d := by
  unfold Int.fract
  ring

/-- The finite shared-phase first moment is exactly the signed true secant. -/
theorem secant_mean (v δ t : ℝ) (delta : 0 < δ) (time : 0 < t) :
    moment v δ t 1 = v := by
  unfold moment
  dsimp only
  calc
    _ = signedScale v δ t * ((⌊spread v δ t⌋ : ℝ) + Int.fract (spread v δ t)) := by ring
    _ = v := by rw [floor_plus_fract,signed_factored_spread v δ t delta time]

/-- The second moment is the squared true secant plus exact quantization noise. -/
theorem secant_second_moment (v δ t : ℝ) (delta : 0 < δ) (time : 0 < t) :
    moment v δ t 2 = v^2 + (δ^2 * Int.fract (spread v δ t) * (1 - Int.fract (spread v δ t))) / (4*t^2) := by
  let d := spread v δ t
  let r := Int.fract d
  let s := signedScale v δ t
  change (1-r)*(s*(⌊d⌋ : ℝ))^2 + r*(s*((⌊d⌋ : ℝ)+1))^2 = v^2 + (δ^2*r*(1-r))/(4*t^2)
  calc
    _ = (s*((⌊d⌋ : ℝ)+r))^2 + s^2*r*(1-r) := by ring
    _ = v^2 + (δ^2*r*(1-r))/(4*t^2) := by
      dsimp only [r,s,d]
      rw [floor_plus_fract,signed_factored_spread v δ t delta time,sign_does_not_change_square]
      unfold scale
      ring

/-- The variance of the two-count secant mixture is its excess above v². -/
theorem secant_variance (v δ t : ℝ) (delta : 0 < δ) (time : 0 < t) :
    moment v δ t 2 - (moment v δ t 1)^2 =
      (δ^2 * Int.fract (spread v δ t) * (1 - Int.fract (spread v δ t))) / (4*t^2) := by
  rw [secant_mean v δ t delta time,secant_second_moment v δ t delta time]
  ring

private theorem count_second_moment_small (d : ℝ) (nonneg : 0 ≤ d) (at_most_one : d ≤ 1) :
    (1 - Int.fract d)*(⌊d⌋ : ℝ)^2 + Int.fract d*((⌊d⌋ : ℝ)+1)^2 = d := by
  rcases lt_or_eq_of_le at_most_one with small | boundary
  · have h : ⌊d⌋ = 0 := Int.floor_eq_zero_iff.mpr ⟨nonneg,small⟩
    simp [Int.fract,h]
  · rw [boundary]
    norm_num

/-- If at most one bin separates the unquantized endpoints, the exact squared
    sensitivity is proportional to the inverse radius. -/
theorem sub_bin_second_moment (v δ t : ℝ) (delta : 0 < δ) (time : 0 < t)
    (one_bin : 2*t*|v| ≤ δ) : moment v δ t 2 = δ*|v|/(2*t) := by
  let d := spread v δ t
  let s := signedScale v δ t
  have left : 0 ≤ d := div_nonneg (mul_nonneg (mul_nonneg zero_le_two time.le) (abs_nonneg _)) delta.le
  have right : d ≤ 1 := by exact (div_le_one delta).2 one_bin
  change (1-Int.fract d)*(s*(⌊d⌋ : ℝ))^2 + Int.fract d*(s*((⌊d⌋ : ℝ)+1))^2 = _
  calc
    _ = s^2 * ((1 - Int.fract d)*(⌊d⌋ : ℝ)^2 + Int.fract d*((⌊d⌋ : ℝ)+1)^2) := by ring
    _ = (scale δ t)^2 * d := by dsimp only [s]; rw [count_second_moment_small d left right,sign_does_not_change_square]
    _ = scale δ t * |v| := by
      rw [pow_two,mul_assoc]
      exact congrArg (fun a => scale δ t * a) (factored_spread v δ t delta time)
    _ = _ := by unfold scale; ring

/-- Halving the radius doubles the raw second moment throughout this branch,
    including the zero-slope boundary where both values are zero. -/
theorem sub_bin_halving_doubles_second_moment (v δ t : ℝ) (delta : 0 < δ) (time : 0 < t)
    (one_bin : 2*t*|v| ≤ δ) : moment v δ (t/2) 2 = 2 * moment v δ t 2 := by
  have half_pos : 0 < t/2 := half_pos time
  have half_bin : 2*(t/2)*|v| ≤ δ := by
    have nn : 0 ≤ t*|v| := mul_nonneg time.le (abs_nonneg _)
    nlinarith
  rw [sub_bin_second_moment v δ (t/2) delta half_pos half_bin,sub_bin_second_moment v δ t delta time one_bin]
  ring

end KAM.UniformQuantizedSecant
