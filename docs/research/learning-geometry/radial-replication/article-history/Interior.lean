import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

/-!
For example, f(a) may be a fixed panel's mean log(1 + a*r) with r > -1.
The hypotheses refer to the saving on that panel. The right derivative is
specified by a one-sided limit of the difference quotient. We do not need
concavity. The proof neither identifies the best fraction nor certifies a
prespecified fraction, a deployable way to select it, or transfer.
-/
namespace Interior
open Filter Topology Set
variable {f : ℝ → ℝ} {d : ℝ}

theorem witness (h0 : f 0 = 0) (hd : 0 < d)
    (slope : Tendsto (fun a => (f a - f 0)/a) (𝓝[>] 0) (𝓝 d)) :
    ∃ a ∈ Ioo (0:ℝ) 1, 0 < f a := by
  have good : ∀ᶠ a in 𝓝[>] (0:ℝ), 0 < (f a - f 0)/a :=
    slope.eventually (lt_mem_nhds hd)
  have small : ∀ᶠ a in 𝓝[>] (0:ℝ), a < 1 :=
    eventually_nhdsWithin_of_eventually_nhds (Iio_mem_nhds zero_lt_one)
  have pos : ∀ᶠ a in 𝓝[>] (0:ℝ), 0 < a := self_mem_nhdsWithin
  obtain ⟨a,hp,hs,hg⟩ := (pos.and (small.and good)).exists
  rw [h0,sub_zero,div_pos_iff_of_pos_right hp] at hg
  exact ⟨a,⟨hp,hs⟩,hg⟩

theorem maximize (hc : ContinuousOn f (Icc 0 1)) (h0 : f 0 = 0) (h1 : f 1 < 0)
    (hw : ∃ a ∈ Ioo (0:ℝ) 1, 0 < f a) :
    ∃ b ∈ Ioo (0:ℝ) 1, 0 < f b ∧ ∀ a ∈ Icc (0:ℝ) 1, f a ≤ f b := by
  obtain ⟨a,ha,hp⟩ := hw
  have ha' : a ∈ Icc (0:ℝ) 1 := ⟨ha.1.le,ha.2.le⟩
  obtain ⟨b,hb,hm⟩ := isCompact_Icc.exists_isMaxOn ⟨a,ha'⟩ hc
  have hpos := hp.trans_le (hm ha')
  have low : 0 < b := lt_of_le_of_ne hb.1 (by intro eq; rw [← eq] at hpos; linarith)
  have high : b < 1 := lt_of_le_of_ne hb.2 (by intro eq; rw [eq] at hpos; linarith)
  exact ⟨b,⟨low,high⟩,hpos,fun _ h => hm h⟩

theorem optimum (hc : ContinuousOn f (Icc 0 1)) (h0 : f 0 = 0) (h1 : f 1 < 0)
    (hd : 0 < d) (slope : Tendsto (fun a => (f a - f 0)/a) (𝓝[>] 0) (𝓝 d)) :
    ∃ b ∈ Ioo (0:ℝ) 1, 0 < f b ∧ ∀ a ∈ Icc (0:ℝ) 1, f a ≤ f b :=
  maximize hc h0 h1 (witness h0 hd slope)

end Interior
#print axioms Interior.witness
#print axioms Interior.maximize
#print axioms Interior.optimum
