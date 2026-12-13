import Reversal
import Mathlib.Tactic.FieldSimp

namespace Manuals
noncomputable section
open Real Finset TokenRank RankSlack Reversal
variable {V : Type*} [Fintype V] [LinearOrder V] {p : V → ℝ} {y : V}

def r (p : V → ℝ) (y : V) : ℝ := (TokenRank.rank p y : ℝ)
def mass (p : V → ℝ) (y : V) := RankSlack.head p (leading p y)
def slack (p : V → ℝ) (y : V) := -log (r p y * p y)

theorem bound (law : Law p) (hp : 0 < p y) :
    0 < r p y * p y ∧ r p y * p y ≤ mass p y ∧ mass p y ≤ 1 := by
  obtain ⟨hy,h⟩ := leading_facts p y
  obtain ⟨h1,h2⟩ := positive hy hp h
  refine ⟨h1,h2,?_⟩
  unfold mass
  linarith only [partition law (leading p y), (RankSlack.nonnegative law h).1]

theorem identity (hp : 0 < p y) :
    loss p y = orderCost p y + slack p y ∧
    slack p y = missing p y + concentration p y := by
  have h : loss p y = orderCost p y + slack p y := by
    unfold loss orderCost slack r
    rw [log_mul (Nat.cast_pos.mpr (rank_pos p y) : (0:ℝ)<_).ne' hp.ne']
    ring
  exact ⟨h,by linarith only [actual_split hp,h]⟩

theorem tail (law : Law p) :
    1 - ((Fintype.card V : ℝ) - r p y) * p y ≤ mass p y := by
  have ht : (∑ i ∈ (leading p y)ᶜ, p i) ≤ ((Fintype.card V : ℝ) - r p y) * p y := by
    calc
      _ ≤ ∑ _i ∈ (leading p y)ᶜ, p y := by
        apply sum_le_sum
        intro i hi
        by_contra! gt
        exact (mem_compl.mp hi) (mem_filter.mpr ⟨mem_univ i, Or.inl gt⟩)
      _ = _ := by
        rw [sum_const, nsmul_eq_mul, card_compl, Nat.cast_sub (card_le_univ _)]
        rfl
  unfold mass RankSlack.head
  linarith only [ht,(sum_add_sum_compl (leading p y) p).trans law.unit]

theorem lower (law : Law p) (hp : 0 < p y) :
    let m := max (r p y*p y) (1-((Fintype.card V : ℝ)-r p y)*p y)
    missing p y ≤ -log m ∧ log (m/(r p y*p y)) ≤ concentration p y := by
  intro m
  obtain ⟨h,hu,_⟩ := bound law hp
  have hm : 0 < m := lt_of_lt_of_le h (le_max_left _ _)
  have hm' : m ≤ mass p y := max_le hu (tail law)
  exact ⟨neg_le_neg (log_le_log hm hm'),log_le_log (div_pos hm h) (div_le_div_of_nonneg_right hm' h.le)⟩

/-- KL(U_A || p), supported only on the leading set A. -/
def uniformKL (p : V → ℝ) (y : V) :=
  (∑ i ∈ leading p y, -log (r p y * p i)) / r p y

def gap (p : V → ℝ) (y : V) :=
  (∑ i ∈ leading p y, log (p i / p y)) / r p y

theorem gap_nonneg (hp : 0 < p y) : 0 ≤ gap p y := by
  apply div_nonneg _ (Nat.cast_nonneg _)
  apply sum_nonneg
  intro i hi
  exact log_nonneg ((one_le_div hp).mpr ((leading_facts p y).2 i hi))

theorem information (hp : 0 < p y) : slack p y = uniformKL p y + gap p y := by
  have hr : 0 < r p y := Nat.cast_pos.mpr (rank_pos p y)
  unfold uniformKL gap
  rw [← add_div,eq_div_iff hr.ne']
  calc
    _ = ∑ _i ∈ leading p y, slack p y := by rw [sum_const,nsmul_eq_mul,mul_comm];rfl
    _ = _ := by
      rw [← sum_add_distrib]
      apply sum_congr rfl
      intro i hi
      have hi' := hp.trans_le ((leading_facts p y).2 i hi)
      unfold slack
      rw [log_mul hr.ne' hp.ne',log_mul hr.ne' hi'.ne',log_div hi'.ne' hp.ne']
      ring

theorem sandwich (law : Law p) (hp : 0 < p y) :
    missing p y ≤ uniformKL p y ∧ uniformKL p y ≤ slack p y := by
  refine ⟨?_,by linarith only [gap_nonneg hp,information hp]⟩
  have hr : 0 < r p y := Nat.cast_pos.mpr (rank_pos p y)
  have hm : 0 < mass p y := (bound law hp).1.trans_le (bound law hp).2.1
  unfold uniformKL
  rw [le_div_iff₀ hr]
  calc
    _ = ∑ i ∈ leading p y, (missing p y + 1 - (r p y * p i)/mass p y) := by
      simp only [sum_sub_distrib,sum_const,nsmul_eq_mul,div_eq_mul_inv,← sum_mul,← mul_sum]
      rw [← div_eq_mul_inv]
      change _ = r p y * (missing p y + 1) - r p y * mass p y / mass p y
      rw [mul_div_cancel_right₀ _ hm.ne']
      ring
    _ ≤ _ := by
      apply sum_le_sum
      intro i hi
      have ht := mul_pos hr (hp.trans_le ((leading_facts p y).2 i hi))
      have help := log_le_sub_one_of_pos (div_pos ht hm)
      rw [log_div ht.ne' hm.ne'] at help
      change -log (mass p y) + 1 - _ ≤ _
      linarith

theorem projected (lossSaving rankSaving dlo dhi rlo rhi : ℝ)
    (d : dlo ≤ lossSaving ∧ lossSaving ≤ dhi)
    (ranks : rlo ≤ rankSaving ∧ rankSaving ≤ rhi) :
    rlo - dhi ≤ rankSaving - lossSaving ∧ rankSaving - lossSaving ≤ rhi - dlo :=
  ⟨sub_le_sub ranks.1 d.2,sub_le_sub ranks.2 d.1⟩

end
end Manuals
#print axioms Manuals.bound
#print axioms Manuals.identity
#print axioms Manuals.tail
#print axioms Manuals.lower
#print axioms Manuals.gap_nonneg
#print axioms Manuals.information
#print axioms Manuals.sandwich
#print axioms Manuals.projected
