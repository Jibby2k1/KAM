import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace SiLUScoreGeometry

abbrev Point := ℝ × ℝ

noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))
noncomputable def norm (p : Point) : ℝ := Real.sqrt (p.1 ^ 2 + p.2 ^ 2)
noncomputable def feature (p : Point) : Point :=
  let z := (silu p.1, silu p.2)
  let scale := norm p / norm z
  (scale * z.1, scale * z.2)

def dot (p q : Point) : ℝ := p.1 * q.1 + p.2 * q.2

theorem silu_positive {t : ℝ} (ht : 0 < t) : 0 < silu t := by
  unfold silu
  positivity

theorem silu_negative {t : ℝ} (ht : 0 < t) : silu (-t) < 0 := by
  unfold silu
  exact div_neg_of_neg_of_pos (neg_lt_zero.mpr ht) (by positivity)

theorem silu_pair_positive {t : ℝ} (ht : 0 < t) :
    0 < silu t + silu (-t) := by
  have hpos : 0 < 1 + Real.exp t := by positivity
  have hneg : 0 < 1 + Real.exp (-t) := by positivity
  have hgap : 0 < Real.exp t - Real.exp (-t) :=
    sub_pos.mpr (Real.exp_lt_exp.mpr (by linarith))
  unfold silu
  rw [neg_neg, div_add_div _ _ (ne_of_gt hneg) (ne_of_gt hpos)]
  apply div_pos _ (mul_pos hneg hpos)
  convert mul_pos ht hgap using 1; ring

theorem norm_positive_of_first_ne_zero (p : Point) (hp : p.1 ≠ 0) :
    0 < norm p := by
  apply Real.sqrt_pos.2
  exact add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero hp) (sq_nonneg p.2)

theorem scale_positive (p : Point) (hp : p.1 ≠ 0) :
    0 < norm p / norm (silu p.1, silu p.2) := by
  have hs : silu p.1 ≠ 0 := by
    unfold silu
    exact div_ne_zero hp (by positivity)
  exact div_pos (norm_positive_of_first_ne_zero p hp) (norm_positive_of_first_ne_zero _ hs)

theorem opposite_queries_cannot_agree_strictly (p k₁ k₂ : Point) :
    ¬ (dot p k₁ < dot p k₂ ∧ dot (-p.1, -p.2) k₁ < dot (-p.1, -p.2) k₂) := by
  have neg_dot (k : Point) : dot (-p.1, -p.2) k = -dot p k := by
    simp only [dot]
    ring
  rw [neg_dot k₁, neg_dot k₂]
  intro h
  linarith [h.1, h.2]

theorem diagonal_dot_tie_identity (t : ℝ) :
    dot (t, -t) (t,t) = dot (t, -t) (-t,-t) ∧
    dot (-t, t) (t,t) = dot (-t, t) (-t,-t) := by
  constructor <;> simp [dot]

theorem diagonal_dot_strict_silu {t : ℝ} (ht : 0 < t) :
    dot (feature (t, -t)) (feature (-t,-t)) <
        dot (feature (t, -t)) (feature (t,t)) ∧
    dot (feature (-t, t)) (feature (-t,-t)) <
        dot (feature (-t, t)) (feature (t,t)) := by
  have hn : -t < 0 := neg_lt_zero.mpr ht
  have pos := silu_positive ht
  have neg := silu_negative ht
  have hpair := silu_pair_positive ht
  have ha := scale_positive (t, -t) ht.ne'
  have hb := scale_positive (-t, t) hn.ne
  have hc := scale_positive (t, t) ht.ne'
  have hd := scale_positive (-t, -t) hn.ne
  have hc' := mul_pos hc pos
  have hd' := mul_neg_of_pos_of_neg hd neg
  have ha' := mul_pos ha hpair
  have hb' := mul_pos hb hpair
  constructor
  · simp only [dot, feature]
    calc
      _ = (norm (t, -t) / norm (silu t, silu (-t)) * (silu t + silu (-t))) *
            (norm (-t, -t) / norm (silu (-t), silu (-t)) * silu (-t)) := by ring
      _ < 0 := mul_neg_of_pos_of_neg ha' hd'
      _ < (norm (t, -t) / norm (silu t, silu (-t)) * (silu t + silu (-t))) *
            (norm (t, t) / norm (silu t, silu t) * silu t) := mul_pos ha' hc'
      _ = _ := by ring
  · simp only [dot, feature]
    calc
      _ = (norm (-t, t) / norm (silu (-t), silu t) * (silu t + silu (-t))) *
            (norm (-t, -t) / norm (silu (-t), silu (-t)) * silu (-t)) := by ring
      _ < 0 := mul_neg_of_pos_of_neg hb' hd'
      _ < (norm (-t, t) / norm (silu (-t), silu t) * (silu t + silu (-t))) *
            (norm (t, t) / norm (silu t, silu t) * silu t) := mul_pos hb' hc'
      _ = _ := by ring

#print axioms opposite_queries_cannot_agree_strictly
#print axioms diagonal_dot_tie_identity
#print axioms diagonal_dot_strict_silu

end SiLUScoreGeometry
