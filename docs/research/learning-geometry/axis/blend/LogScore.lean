import Average

open Equiv
noncomputable section
namespace Routing

/-- Probabilities assigned to the realized outcome. Strict positivity is enough. -/
structure Row where
  p : ℝ
  q : ℝ
  hp : 0 < p
  hq : 0 < q

abbrev Weight := Set.Icc (0 : ℝ) 1

def mix (r : Row) (a : Weight) : ℝ := r.p + a.val * (r.q - r.p)
def skill (r : Row) : ℝ := r.q / r.p
def score (r : Row) (a : Weight) : ℝ := Real.log (mix r a)
def slope (r : Row) (a : Weight) : ℝ := (r.q - r.p) / mix r a

theorem mix_pos (r : Row) (a : Weight) : 0 < mix r a := by
  unfold mix
  rcases le_total r.p r.q with h|h
  · exact add_pos_of_pos_of_nonneg r.hp (mul_nonneg a.property.1 (sub_nonneg.mpr h))
  · linarith [r.hq, mul_nonneg (sub_nonneg.mpr a.property.2) (sub_nonneg.mpr h)]

theorem log_bounds {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    (x-y)/x ≤ Real.log x - Real.log y ∧ Real.log x - Real.log y ≤ (x-y)/y := by
  have hu := Real.log_le_sub_one_of_pos (div_pos hx hy)
  have hl := Real.log_le_sub_one_of_pos (div_pos hy hx)
  rw [Real.log_div hx.ne' hy.ne'] at hu
  rw [Real.log_div hy.ne' hx.ne'] at hl
  rw [sub_div, sub_div, div_self hx.ne', div_self hy.ne']
  exact ⟨by linarith, hu⟩

theorem slope_diff (r s : Row) (a : Weight) :
    slope r a - slope s a =
      r.p * s.p * (skill r - skill s) / (mix r a * mix s a) := by
  have hr := mix_pos r a
  have hs := mix_pos s a
  have hp := r.hp
  have hq := s.hp
  unfold slope skill
  field_simp
  unfold mix
  ring

def own (r s : Row) (a b : Weight) := mix r a * mix s b
def crossed (r s : Row) (a b : Weight) := mix r b * mix s a
def gap (r s : Row) (a b : Weight) := (a.val-b.val) * (skill r-skill s)
def swapGain (r s : Row) (a b : Weight) :=
  score r a + score s b - (score r b + score s a)

theorem determinant (r s : Row) (a b : Weight) :
    own r s a b - crossed r s a b = (r.p * s.p) * gap r s a b := by
  have hp := r.hp
  have hq := s.hp
  unfold own crossed mix gap skill
  field_simp
  ring

theorem swap_log (r s : Row) (a b : Weight) :
    swapGain r s a b = Real.log (own r s a b / crossed r s a b) := by
  unfold swapGain score own crossed
  have hra := mix_pos r a
  have hrb := mix_pos r b
  have hsa := mix_pos s a
  have hsb := mix_pos s b
  rw [Real.log_div (mul_pos hra hsb).ne' (mul_pos hrb hsa).ne',
      Real.log_mul hra.ne' hsb.ne', Real.log_mul hrb.ne' hsa.ne']

theorem swap_pos (r s : Row) (a b : Weight) :
    0 < swapGain r s a b ↔ 0 < gap r s a b := by
  have hx : 0 < own r s a b := mul_pos (mix_pos r a) (mix_pos s b)
  have hy : 0 < crossed r s a b := mul_pos (mix_pos r b) (mix_pos s a)
  rw [swap_log, Real.log_div hx.ne' hy.ne', sub_pos,
      Real.log_lt_log_iff hy hx, ← sub_pos, determinant,
      mul_pos_iff_of_pos_left (mul_pos r.hp s.hp)]

theorem swap_nonneg (r s : Row) (a b : Weight) :
    0 ≤ swapGain r s a b ↔ 0 ≤ gap r s a b := by
  have hx : 0 < own r s a b := mul_pos (mix_pos r a) (mix_pos s b)
  have hy : 0 < crossed r s a b := mul_pos (mix_pos r b) (mix_pos s a)
  rw [swap_log, Real.log_div hx.ne' hy.ne', sub_nonneg,
      Real.log_le_log_iff hy hx, ← sub_nonneg, determinant,
      mul_nonneg_iff_of_pos_left (mul_pos r.hp s.hp)]

theorem swap_bounds (r s : Row) (a b : Weight) :
    r.p*s.p * gap r s a b / own r s a b ≤ swapGain r s a b ∧
    swapGain r s a b ≤ r.p*s.p * gap r s a b / crossed r s a b := by
  have hx : 0 < own r s a b := mul_pos (mix_pos r a) (mix_pos s b)
  have hy : 0 < crossed r s a b := mul_pos (mix_pos r b) (mix_pos s a)
  rw [← determinant, swap_log, Real.log_div hx.ne' hy.ne']
  exact log_bounds hx hy

variable {I : Type*} [Fintype I]
attribute [local instance] permutations

def assigned (r : I → Row) (a : I → Weight) :=
  avg fun i => score (r i) (a i)

def shuffled (r : I → Row) (a : I → Weight) :=
  avg fun σ : Perm I => avg fun i => score (r i) (a (σ i))

theorem permutation_exact (r : I → Row) (a : I → Weight) :
    assigned r a - shuffled r a =
    avg (fun i => avg fun j => swapGain (r i) (r j) (a i) (a j)) / 2 :=
  reassignment (fun i j => score (r i) (a j))

theorem permutation_ratio (r : I → Row) (a : I → Weight) :
    assigned r a - shuffled r a =
    avg (fun i => avg fun j => Real.log
      (own (r i) (r j) (a i) (a j) / crossed (r i) (r j) (a i) (a j))) / 2 := by
  rw [permutation_exact]
  simp_rw [swap_log]

theorem sorted_gain (r : I → Row) (a : I → Weight)
    (h : ∀ i j, 0 ≤ gap (r i) (r j) (a i) (a j))
    (i j : I) (hij : 0 < gap (r i) (r j) (a i) (a j)) :
    shuffled r a < assigned r a := by
  rw [← sub_pos, permutation_exact]
  have hn (k l : I) := (swap_nonneg _ _ _ _).mpr (h k l)
  exact div_pos (avg_pos (fun k => avg_nonneg (hn k)) i
    (avg_pos (hn i) j ((swap_pos _ _ _ _).mpr hij))) (by norm_num)

end Routing

#print axioms Routing.mix_pos
#print axioms Routing.log_bounds
#print axioms Routing.slope_diff
#print axioms Routing.determinant
#print axioms Routing.swap_log
#print axioms Routing.swap_pos
#print axioms Routing.swap_nonneg
#print axioms Routing.swap_bounds
#print axioms Routing.permutation_exact
#print axioms Routing.permutation_ratio
#print axioms Routing.sorted_gain
