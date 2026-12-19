import GibbsRow
open Real Finset
noncomputable section
namespace Coupled
variable {V I : Type*} [Fintype V] [Fintype I]

def column (r : I → V → ℝ) (v : V) := ∑ i, r i v
def observed [DecidableEq V] (y : I → V) (v : V) :=
  ∑ i, if y i = v then (1 : ℝ) else 0
def nll (z : I → V → ℝ) (y : I → V) (b : V → ℝ) :=
  ∑ i, (log (normalizer (z i + b)) - (z i + b) (y i))
def lower (z r : I → V → ℝ) (y : I → V) :=
  (∑ i, entropy (r i)) + (∑ i, weighted (r i) (z i)) - ∑ i, z i (y i)
def gap (z r : I → V → ℝ) (b : V → ℝ) :=
  ∑ i, kl (r i) (soft (z i + b))

theorem weighted_add (r z b : V → ℝ) :
    weighted r (z + b) = weighted r z + weighted r b := by
  simp only [weighted, Pi.add_apply, mul_add, sum_add_distrib]

theorem column_pair (r : I → V → ℝ) (b : V → ℝ) :
    weighted (column r) b = ∑ i, weighted (r i) b := by
  simp only [weighted, column, Finset.sum_mul]
  rw [sum_comm]

theorem observed_pair [DecidableEq V] (y : I → V) (b : V → ℝ) :
    weighted (observed y) b = ∑ i, b (y i) := by
  simp only [weighted, observed, Finset.sum_mul]
  rw [sum_comm]
  simp [ite_mul]

variable [Nonempty V] {r : I → V → ℝ}

theorem gap_nonneg (hr : ∀ i v, 0 ≤ r i v) (hs : ∀ i, ∑ v, r i v = 1)
    (z : I → V → ℝ) (b : V → ℝ) : 0 ≤ gap z r b :=
  sum_nonneg (fun i _ => kl_nonneg (hr i) (hs i) _)

theorem gap_zero (hr : ∀ i v, 0 ≤ r i v) (hs : ∀ i, ∑ v, r i v = 1)
    (z : I → V → ℝ) (b : V → ℝ) :
    gap z r b = 0 ↔ ∀ i, r i = soft (z i + b) := by
  rw [gap, sum_eq_zero_iff_of_nonneg (fun i _ => kl_nonneg (hr i) (hs i) (z i + b))]
  exact ⟨fun h i => (kl_zero (hr i) (hs i) _).mp (h i (mem_univ i)),
    fun h i _ => (kl_zero (hr i) (hs i) _).mpr (h i)⟩

variable [DecidableEq V] {y : I → V}

theorem with_residual (hs : ∀ i, ∑ v, r i v = 1)
    (z : I → V → ℝ) (y : I → V) (b : V → ℝ) :
    nll z y b - lower z r y =
      gap z r b + (weighted (column r) b - weighted (observed y) b) := by
  have he (i : I) := row_identity (hs i) (z i + b)
  rw [column_pair, observed_pair]
  simp only [nll, he, weighted_add, Pi.add_apply, sum_sub_distrib, sum_add_distrib, gap, lower]
  ring

theorem exact_gap (hs : ∀ i, ∑ v, r i v = 1) (hc : column r = observed y)
    (z : I → V → ℝ) (b : V → ℝ) :
    nll z y b - lower z r y = gap z r b := by
  rw [with_residual hs, hc, sub_self, add_zero]

theorem certificate (hr : ∀ i v, 0 ≤ r i v) (hs : ∀ i, ∑ v, r i v = 1)
    (hc : column r = observed y) (z : I → V → ℝ) (b : V → ℝ) :
    lower z r y ≤ nll z y b := by
  rw [← sub_nonneg, exact_gap hs hc]
  exact gap_nonneg hr hs z b

theorem tight_iff (hr : ∀ i v, 0 ≤ r i v) (hs : ∀ i, ∑ v, r i v = 1)
    (hc : column r = observed y) (z : I → V → ℝ) (b : V → ℝ) :
    nll z y b = lower z r y ↔ ∀ i, r i = soft (z i + b) := by
  rw [← sub_eq_zero, exact_gap hs hc, gap_zero hr hs]

theorem absent_strict [Nonempty I] (hr : ∀ i v, 0 ≤ r i v) (hs : ∀ i, ∑ v, r i v = 1)
    (hc : column r = observed y) (z : I → V → ℝ) (b : V → ℝ)
    (v : V) (hv : observed y v = 0) :
    lower z r y < nll z y b := by
  refine lt_of_le_of_ne (certificate hr hs hc z b) ?_
  intro he
  have hw := (tight_iff hr hs hc z b).mp he.symm
  have hp : 0 < column r v := by
    apply sum_pos _ univ_nonempty
    intro i _
    rw [hw i]
    exact soft_pos _ _
  rw [hc, hv] at hp
  exact (lt_irrefl _) hp

end Coupled
#print axioms Coupled.weighted_add
#print axioms Coupled.column_pair
#print axioms Coupled.observed_pair
#print axioms Coupled.gap_nonneg
#print axioms Coupled.gap_zero
#print axioms Coupled.with_residual
#print axioms Coupled.exact_gap
#print axioms Coupled.certificate
#print axioms Coupled.tight_iff
#print axioms Coupled.absent_strict
