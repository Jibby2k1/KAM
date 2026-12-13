import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Data.Fintype.Prod

/-! Fixed-row group-size correction. Copying is indexed by a Cartesian product. -/
namespace CountPrior
noncomputable section
open Real

variable {I : Type*} [Fintype I]

def mean (f : I → ℝ) : ℝ := (∑ i, f i) / Fintype.card I
def mass (a b : ℝ) := a / (a+b)
def total (s : I → ℝ) := ∑ i, exp (s i)
def remote (s : I → ℝ) := mean (fun i => exp (s i))

/-- A is the exempt numerator in an arbitrary value coordinate and a is its total weight. -/
def output (a A : ℝ) (s v : I → ℝ) :=
  (A + mean (fun i => exp (s i) * v i)) / (a + remote s)

theorem penalty (s v : I → ℝ) :
    ∑ i, exp (s i - log (Fintype.card I)) * v i = mean (fun i => exp (s i) * v i) := by
  by_cases h : Nonempty I
  · have hn : 0 < (Fintype.card I : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
    simp only [mean, exp_sub, exp_log hn, div_eq_mul_inv, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    ring
  · haveI := not_nonempty_iff.mp h
    simp [mean]

theorem penalized_total (s : I → ℝ) :
    ∑ i, exp (s i - log (Fintype.card I)) = remote s := by
  simpa [remote] using penalty s (fun _ => 1)

theorem total_pos [Nonempty I] (s : I → ℝ) : 0 < total s :=
  Finset.sum_pos (fun i _ => exp_pos (s i)) Finset.univ_nonempty

theorem copied_sum (f : I → ℝ) (J : Type*) [Fintype J] :
    (∑ x : I × J, f x.1) = (Fintype.card J : ℝ) * (∑ i, f i) := by
  simp [Fintype.sum_prod_type, Finset.mul_sum]

theorem copied_mean (f : I → ℝ) (J : Type*) [Fintype J] [Nonempty J] :
    mean (fun x : I × J => f x.1) = mean f := by
  have hn : 0 < (Fintype.card J : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  rw [mean, copied_sum f J, Fintype.card_prod, Nat.cast_mul, mul_comm (Fintype.card I : ℝ),
      mul_div_mul_left _ _ hn.ne', mean]

theorem corrected_invariant (a A : ℝ) (s v : I → ℝ) (J : Type*) [Fintype J] [Nonempty J] :
    mass a (remote (fun x : I × J => s x.1)) = mass a (remote s) ∧
    output a A (fun x : I × J => s x.1) (fun x => v x.1) = output a A s v := by
  simp only [output, remote, copied_mean (fun i => exp (s i)) J,
    copied_mean (fun i => exp (s i) * v i) J, and_self]

theorem ordinary_dilution [Nonempty I] {a : ℝ} (ha : 0 < a) (s : I → ℝ)
    (J : Type*) [Fintype J] (hj : 1 < Fintype.card J) :
    mass a (total (fun x : I × J => s x.1)) < mass a (total s) := by
  have hn : 1 < (Fintype.card J : ℝ) := by exact_mod_cast hj
  have hb := total_pos s
  have e : total (fun x : I × J => s x.1) = (Fintype.card J : ℝ) * total s :=
    copied_sum (fun i => exp (s i)) J
  rw [e]
  exact div_lt_div_of_pos_left ha (add_pos ha hb) (by nlinarith)

/-- A uniform learned score shift multiplies the remote contribution by exp(t). -/
theorem score_shift (s : I → ℝ) (t : ℝ) :
    remote (fun i => s i + t) = remote s * exp t := by
  simp only [remote, mean, exp_add, ← Finset.sum_mul]
  ring

theorem competition [Nonempty I] {a : ℝ} (ha : 0 < a) (s : I → ℝ) (t : ℝ) :
    mass a (remote (fun i => s i + t)) < 1/2 ↔ log a - log (remote s) < t := by
  have hb : 0 < remote s := div_pos (total_pos s) (Nat.cast_pos.mpr Fintype.card_pos)
  have hbt := mul_pos hb (exp_pos t)
  rw [score_shift, mass, div_lt_iff₀ (add_pos ha hbt), sub_lt_iff_lt_add',
    ← log_exp t, ← log_mul hb.ne' (exp_pos t).ne', log_lt_log_iff ha hbt, log_exp]
  constructor <;> intro h <;> linarith

theorem uniform_three [Nonempty I] (t : ℝ) :
    mass (3 * exp t) (remote (fun _ : I => t)) = 3/4 := by
  have hn : 0 < (Fintype.card I : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have e : remote (fun _ : I => t) = exp t := by
    simp [remote, mean, mul_comm (Fintype.card I : ℝ), hn.ne']
  rw [e, mass, div_eq_iff (by linarith [exp_pos t] : 3 * exp t + exp t ≠ 0)]
  ring

/-! Information cost on the two groups, with arbitrary fixed conditional laws. -/
def term (p q : ℝ) := p * log (p / q)
def binaryKL (p q : ℝ) := term p q + term (1-p) (1-q)

theorem group_cost (f : I → ℝ) (hf : ∀ i, 0 < f i) (hs : ∑ i, f i = 1) (p q : ℝ) :
    (∑ i, term (p*f i) (q*f i)) = term p q := by
  simp only [term, mul_div_mul_right p q (hf _).ne', ← Finset.sum_mul,
    ← Finset.mul_sum, hs, mul_one]

theorem exact_cost {J : Type*} [Fintype J] (f : I → ℝ) (g : J → ℝ)
    (hf : ∀ i, 0 < f i) (hg : ∀ j, 0 < g j)
    (sf : ∑ i, f i = 1) (sg : ∑ j, g j = 1) (p q : ℝ) :
    (∑ i, term (p*f i) (q*f i)) + (∑ j, term ((1-p)*g j) ((1-q)*g j)) =
    binaryKL p q := by
  rw [group_cost f hf sf, group_cost g hg sg, binaryKL]

theorem odds {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    0 < mass a b ∧ 0 < 1 - mass a b ∧
    log (mass a b) - log (1 - mass a b) = log a - log b := by
  have hab := add_pos ha hb
  have rem : 1 - mass a b = b / (a+b) := by
    unfold mass
    rw [← div_self hab.ne', ← sub_div]
    ring
  rw [rem, mass, log_div ha.ne' hab.ne', log_div hb.ne' hab.ne']
  exact ⟨div_pos ha hab, div_pos hb hab, by ring⟩

theorem sym_cost {p q : ℝ} (hp : 0 < p) (hp' : 0 < 1-p) (hq : 0 < q) (hq' : 0 < 1-q) :
    binaryKL p q + binaryKL q p =
      (q-p) * ((log q - log (1-q)) - (log p - log (1-p))) := by
  unfold binaryKL term
  rw [log_div hp.ne' hq.ne', log_div hq.ne' hp.ne',
      log_div hp'.ne' hq'.ne', log_div hq'.ne' hp'.ne']
  ring

theorem information_cost [Nonempty I] {a : ℝ} (ha : 0 < a) (s : I → ℝ) :
    let p := mass a (total s)
    let q := mass a (remote s)
    binaryKL p q + binaryKL q p = (q-p) * log (Fintype.card I) := by
  have hn : 0 < (Fintype.card I : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hb := total_pos s
  have hm : 0 < remote s := div_pos hb hn
  obtain ⟨hp, hp', op⟩ := odds ha hb
  obtain ⟨hq, hq', oq⟩ := odds ha hm
  dsimp only
  rw [sym_cost hp hp' hq hq', op, oq]
  have e : log (remote s) = log (total s) - log (Fintype.card I) :=
    log_div hb.ne' hn.ne'
  rw [e]
  ring

/-- The normalizing correction cancels within the remote group. -/
theorem conditional [Nonempty I] (s : I → ℝ) (i : I) :
    exp (s i - log (Fintype.card I)) / remote s = exp (s i) / total s := by
  have hn : 0 < (Fintype.card I : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  rw [exp_sub, exp_log hn]
  change exp (s i) / (Fintype.card I : ℝ) / (total s / (Fintype.card I : ℝ)) = _
  rw [div_eq_mul_inv (exp (s i)) (Fintype.card I : ℝ), div_eq_mul_inv (total s), mul_div_mul_right _ _ (inv_ne_zero hn.ne')]

/-- A single remote key competes against all exempt keys and the other remote keys.
    n is the remote count including this key, b is the remaining raw remote weight. -/
theorem single_key {a b n : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (hn : 0 < n) (s : ℝ) :
    1/2 < mass (exp (s - log n)) (a + b/n) ↔ log (n*a+b) < s := by
  have hd := add_pos_of_pos_of_nonneg (mul_pos hn ha) hb
  have htotal := add_pos (div_pos (exp_pos s) hn) (add_pos_of_pos_of_nonneg ha (div_nonneg hb hn.le))
  have test : log (n*a+b) < s ↔ n*a+b < exp s := by rw [← exp_lt_exp, exp_log hd]
  rw [mass, exp_sub, exp_log hn, lt_div_iff₀ htotal, test]
  have e : a + b/n = (n*a+b)/n := by field_simp
  rw [e]
  have d := div_lt_div_iff_of_pos_right (a := n*a+b) (b := exp s) hn
  rw [← d]
  constructor <;> intro h <;> linarith

end
end CountPrior
#print axioms CountPrior.penalty
#print axioms CountPrior.penalized_total
#print axioms CountPrior.total_pos
#print axioms CountPrior.copied_sum
#print axioms CountPrior.copied_mean
#print axioms CountPrior.corrected_invariant
#print axioms CountPrior.ordinary_dilution
#print axioms CountPrior.score_shift
#print axioms CountPrior.competition
#print axioms CountPrior.uniform_three
#print axioms CountPrior.group_cost
#print axioms CountPrior.exact_cost
#print axioms CountPrior.odds
#print axioms CountPrior.sym_cost
#print axioms CountPrior.information_cost
#print axioms CountPrior.conditional
#print axioms CountPrior.single_key
