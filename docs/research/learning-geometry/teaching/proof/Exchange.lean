import Witness

noncomputable section
namespace ByKey
open Finset

variable {I G : Type} [Fintype I]

/-- All ways to rearrange rows without changing their keys. -/
def pool (g : I → G) : Finset (Equiv.Perm I) := by
  classical
  letI : Fintype (Equiv.Perm I) :=
    Fintype.ofInjective (fun p : Equiv.Perm I => (fun i => p i))
      (by intro a b eq; ext i; exact congrFun eq i)
  exact univ.filter fun p => ∀ i, g (p i) = g i

theorem allowed (g : I → G) (p : Equiv.Perm I) :
    p ∈ pool g ↔ ∀ i, g (p i) = g i := by
  classical
  simp [pool]

theorem count_pos (g : I → G) : 0 < ((pool g).card : ℝ) := by
  rw [Nat.cast_pos, card_pos]
  exact ⟨Equiv.refl I, (allowed _ _).2 fun _ => rfl⟩

def avg (g : I → G) (f : Equiv.Perm I → ℝ) :=
  (∑ p ∈ pool g, f p) / (pool g).card

def bar (g : I → G) (h : I → ℝ) (i : I) :=
  avg g fun p => h (p i)

theorem flat (g : I → G) (h : I → ℝ) {i j : I} (hij : g i = g j) :
    bar g h i = bar g h j := by
  classical
  have hs : ∀ k, g (Equiv.swap i j k) = g k := by
    intro k
    by_cases hk : k = i
    · rw [hk, Equiv.swap_apply_left, hij]
    by_cases hl : k = j
    · rw [hl, Equiv.swap_apply_right, hij]
    rw [Equiv.swap_apply_of_ne_of_ne hk hl]
  have moves (p : Equiv.Perm I) (hp : p ∈ pool g) :
      (Equiv.swap i j).trans p ∈ pool g := by
    rw [allowed] at hp ⊢
    intro k
    exact (hp _).trans (hs k)
  have twice (p : Equiv.Perm I) (_ : p ∈ pool g) :
      (Equiv.swap i j).trans ((Equiv.swap i j).trans p) = p := by
    rw [← Equiv.trans_assoc, Equiv.swap_swap, Equiv.refl_trans]
  unfold bar avg
  congr 1
  refine sum_bij' (fun p _ => (Equiv.swap i j).trans p)
    (fun p _ => (Equiv.swap i j).trans p) moves moves twice twice ?_
  intro p _
  rw [Equiv.trans_apply, Equiv.swap_apply_right]

theorem fixed (g : I → G) (b : I → ℝ)
    (hb : ∀ i j, g i = g j → b i = b j) : bar g b = b := by
  funext i
  unfold bar avg
  have hc : (∑ p ∈ pool g, b (p i)) = ∑ _p ∈ pool g, b i :=
    sum_congr rfl fun p hp => hb (p i) i ((allowed g p).mp hp i)
  rw [hc, sum_const, nsmul_eq_mul, mul_div_cancel_left₀ _ (count_pos g).ne']

def dot (e h : I → ℝ) := ∑ i, e i * h i

theorem mean_dot (g : I → G) (e h : I → ℝ) :
    avg g (fun p => dot e (h ∘ p)) = dot e (bar g h) := by
  simp only [avg, bar, dot, Function.comp_apply, div_eq_mul_inv, ← mul_assoc, mul_sum]
  rw [sum_comm, sum_mul]

theorem orthogonal (g : I → G) (e h : I → ℝ)
    (he : ∀ i j, g i = g j → e i = e j) :
    dot e (bar g h) = dot e h := by
  rw [← mean_dot, avg]
  have hc : ∀ p ∈ pool g, dot e (h ∘ p) = dot e h := by
    intro p hp
    unfold dot
    refine Fintype.sum_equiv p _ _ ?_
    intro i
    exact congrArg (fun a => a * h (p i)) (he _ _ ((allowed g p).mp hp i).symm)
  rw [sum_congr rfl hc, sum_const, nsmul_eq_mul, mul_div_cancel_left₀ _ (count_pos g).ne']

theorem comm (e h : I → ℝ) : dot e h = dot h e := by
  unfold dot
  exact sum_congr rfl fun i _ => mul_comm _ _

def between (g : I → G) (e h : I → ℝ) := dot (bar g e) (bar g h)
def center (g : I → G) (h : I → ℝ) (i : I) := h i - bar g h i
def residual (g : I → G) (e h : I → ℝ) := dot (center g e) (center g h)

theorem bar_left (g : I → G) (e h : I → ℝ) :
    dot (bar g e) h = between g e h :=
  (orthogonal g (bar g e) h (fun _ _ hij => flat g e hij)).symm

theorem bar_right (g : I → G) (e h : I → ℝ) :
    dot e (bar g h) = between g e h := by
  rw [comm, bar_left, between, between, comm]

theorem decomposition (g : I → G) (e h : I → ℝ) :
    dot e h = between g e h + residual g e h := by
  have h0 : residual g e h = dot e h - dot (bar g e) h -
      (dot e (bar g h) - between g e h) := by
    simp only [residual, dot, center, between, sub_mul, mul_sub, sum_sub_distrib]
  rw [h0, bar_left, bar_right]
  ring

theorem centered_moment (g : I → G) (e h : I → ℝ) :
    dot e (center g h) = residual g e h := by
  rw [show dot e (center g h) = dot e h - dot e (bar g h) by
    simp only [dot, center, mul_sub, sum_sub_distrib]]
  rw [decomposition g e h, bar_right]
  ring

theorem shuffle_average (g : I → G) (e h : I → ℝ) :
    avg g (fun p => dot e (h ∘ p)) = between g e h := by
  rw [mean_dot, bar_right]

theorem centered_shuffle (g : I → G) (e h : I → ℝ) :
    avg g (fun p => dot e ((center g h) ∘ p)) = 0 := by
  rw [shuffle_average, ← bar_left]
  simp only [dot, center, mul_sub, sum_sub_distrib]
  exact sub_eq_zero.mpr (bar_left g e h)


theorem group_mean [DecidableEq G] (g : I → G) (h : I → ℝ) (i : I) :
    bar g h i = (∑ j ∈ univ.filter (fun j => g j = g i), h j) /
      ↑(univ.filter (fun j => g j = g i)).card := by
  let a (j : I) : ℝ := if g j = g i then 1 else 0
  have eq := orthogonal g a h (fun j k he => by simp [a,he])
  simp only [dot, a, ite_mul, one_mul, zero_mul, ← sum_filter] at eq
  let u := univ.filter fun j => g j = g i
  have hc : 0 < (u.card : ℝ) :=
    Nat.cast_pos.mpr (card_pos.mpr ⟨i,mem_filter.mpr ⟨mem_univ _, rfl⟩⟩)
  have he : (∑ j ∈ u, bar g h j) = ∑ _j ∈ u, bar g h i :=
    sum_congr rfl fun _ hj => flat g h (mem_filter.mp hj).2
  rw [← eq]
  change bar g h i = (∑ j ∈ u, bar g h j) / (u.card : ℝ)
  rw [he, sum_const, nsmul_eq_mul, mul_div_cancel_left₀ _ hc.ne']

theorem energy (g : I → G) (h : I → ℝ) :
    (∑ i, h i ^ 2) = (∑ i, bar g h i ^ 2) + ∑ i, center g h i ^ 2 := by
  simpa only [dot, between, residual, pow_two] using decomposition g h h

theorem no_within (g : I → G) (e h : I → ℝ)
    (hc : ∀ i j, g i = g j → h i = h j) : residual g e h = 0 := by
  rw [← centered_moment]
  simp [dot, center, fixed g h hc]

#print axioms allowed
#print axioms count_pos
#print axioms flat
#print axioms fixed
#print axioms mean_dot
#print axioms orthogonal
#print axioms comm
#print axioms bar_left
#print axioms bar_right
#print axioms decomposition
#print axioms centered_moment
#print axioms shuffle_average
#print axioms centered_shuffle
#print axioms group_mean
#print axioms energy
#print axioms no_within
end ByKey
