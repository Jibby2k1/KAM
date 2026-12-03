import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.DistributedRelay

noncomputable section

/-- World s is present until this relay alone receives its counterpart's value. -/
def transferred (s : ℝ) (patch : Bool) : ℝ := if patch then -s else s

def majority3 (x y z : ℝ) : ℝ := (x + y + z - x*y*z) / 2

def votes (a b c : Bool) : ℕ :=
  (if a then 1 else 0) + (if b then 1 else 0) + (if c then 1 else 0)

def read3 (s : ℝ) (a b c : Bool) : ℝ :=
  majority3 (transferred s a) (transferred s b) (transferred s c)

/-- The computation is fixed for all coalitions and both host worlds. -/
theorem read3_threshold {s : ℝ} (world : s = 1 ∨ s = -1) (a b c : Bool) :
    read3 s a b c = if 2 ≤ votes a b c then -s else s := by
  rcases world with rfl | rfl <;> cases a <;> cases b <;> cases c <;>
    norm_num [read3, transferred, majority3, votes]

theorem natural_and_singletons {s : ℝ} (world : s = 1 ∨ s = -1) :
    read3 s false false false = s ∧
    read3 s true false false = s ∧
    read3 s false true false = s ∧
    read3 s false false true = s := by
  simp [read3_threshold world, votes]

theorem any_copatched_pair_and_triple {s : ℝ} (world : s = 1 ∨ s = -1) :
    read3 s true true false = -s ∧
    read3 s true false true = -s ∧
    read3 s false true true = -s ∧
    read3 s true true true = -s := by
  simp [read3_threshold world, votes]

/-- One fixed threshold on the aggregate of k sign-carrying relays. -/
def thresholdRead (x : ℝ) := if 0 < x then (1 : ℝ) else -1

/-- Votes from k-j host copies and j opposite-world copies sum to this signed value. -/
def voteMass (k j : ℕ) (s : ℝ) : ℝ := ((k : ℝ) - 2*(j : ℝ))*s

theorem threshold_many_below {k j : ℕ} {s : ℝ} (world : s = 1 ∨ s = -1)
    (less : 2*j < k) : thresholdRead (voteMass k j s) = s := by
  have h : (2 : ℝ)*(j : ℝ) < (k : ℝ) := by exact_mod_cast less
  rcases world with rfl | rfl
  · unfold thresholdRead voteMass
    rw [if_pos (by linarith)]
  · unfold thresholdRead voteMass
    rw [if_neg (by linarith)]

theorem threshold_many_above {k j : ℕ} {s : ℝ} (world : s = 1 ∨ s = -1)
    (more : k < 2*j) : thresholdRead (voteMass k j s) = -s := by
  have h : (k : ℝ) < (2 : ℝ)*(j : ℝ) := by exact_mod_cast more
  rcases world with rfl | rfl
  · unfold thresholdRead voteMass
    rw [if_neg (by linarith)]
  · unfold thresholdRead voteMass
    rw [if_pos (by linarith)]
    norm_num

theorem majority_any_singleton_silent {k : ℕ} (atLeast : 3 ≤ k) {s : ℝ}
    (world : s = 1 ∨ s = -1) :
    thresholdRead (voteMass k 0 s) = s ∧ thresholdRead (voteMass k 1 s) = s := by
  constructor
  · apply threshold_many_below world
    omega
  · apply threshold_many_below world
    omega

/-- For 2m+1 coactive relays the first reversing coalition has m+1 swaps. -/
theorem odd_majority_exact_crossing (m : ℕ) {s : ℝ} (world : s = 1 ∨ s = -1) :
    (∀ j ≤ m, thresholdRead (voteMass (2*m+1) j s) = s) ∧
    thresholdRead (voteMass (2*m+1) (m+1) s) = -s := by
  constructor
  · intro j hj
    apply threshold_many_below world
    omega
  · apply threshold_many_above world
    omega

/-- Pair interaction at fixed values of all other intervention coordinates. -/
def pairDifference (f00 f10 f01 f11 : ℝ) : ℝ := f11 - f10 - f01 + f00

def interaction3 (f : Bool → Bool → Bool → ℝ) : ℝ :=
  f true true true - f true true false - f true false true - f false true true
    + f true false false + f false true false + f false false true - f false false false

/-- The baseline-centered coalition expansion on three coordinates. -/
theorem coalition_reconstruct (f : Bool → Bool → Bool → ℝ) (a b c : Bool) :
    f a b c = f false false false
      + (if a then f true false false - f false false false else 0)
      + (if b then f false true false - f false false false else 0)
      + (if c then f false false true - f false false false else 0)
      + (if a && b then pairDifference (f false false false) (f true false false)
          (f false true false) (f true true false) else 0)
      + (if a && c then pairDifference (f false false false) (f true false false)
          (f false false true) (f true false true) else 0)
      + (if b && c then pairDifference (f false false false) (f false true false)
          (f false false true) (f false true true) else 0)
      + (if a && b && c then interaction3 f else 0) := by
  cases a <;> cases b <;> cases c <;> simp [pairDifference, interaction3] <;> ring

theorem majority_pair_coefficients {s : ℝ} (world : s = 1 ∨ s = -1) :
    pairDifference (read3 s false false false) (read3 s true false false)
      (read3 s false true false) (read3 s true true false) = -2*s ∧
    pairDifference (read3 s false false false) (read3 s true false false)
      (read3 s false false true) (read3 s true false true) = -2*s ∧
    pairDifference (read3 s false false false) (read3 s false true false)
      (read3 s false false true) (read3 s false true true) = -2*s := by
  simp only [pairDifference, read3_threshold world]
  norm_num [votes]
  ring

theorem majority_third_coefficient {s : ℝ} (world : s = 1 ∨ s = -1) :
    interaction3 (read3 s) = 4*s := by
  simp only [interaction3, read3_threshold world]
  norm_num [votes]
  ring

theorem additive_pair_zero (offset a₀ a₁ b₀ b₁ : ℝ) :
    pairDifference (offset+a₀+b₀) (offset+a₁+b₀) (offset+a₀+b₁) (offset+a₁+b₁) = 0 := by
  unfold pairDifference
  ring

/-- This witness cannot be explained by adding one separate function per edited relay. -/
theorem majority_not_additive {s : ℝ} (world : s = 1 ∨ s = -1) :
    ¬ ∃ (offset : ℝ) (u v w : Bool → ℝ), ∀ a b c,
      read3 s a b c = offset + u a + v b + w c := by
  rintro ⟨offset,u,v,w,additive⟩
  have eq := (majority_pair_coefficients world).1
  rw [additive false false false, additive true false false, additive false true false,
      additive true true false] at eq
  have zero : pairDifference (offset + u false + v false + w false)
      (offset + u true + v false + w false) (offset + u false + v true + w false)
      (offset + u true + v true + w false) = 0 := by
    unfold pairDifference
    ring
  rw [zero] at eq
  rcases world with rfl | rfl <;> norm_num at eq

/-- With unmatched single-row effects bounded, a large joint effect certifies interaction. -/
theorem pair_interaction_tolerance (a b c d ε₁ ε₂ δ : ℝ)
    (first : |b-a| ≤ ε₁) (second : |c-a| ≤ ε₂) (joint : δ ≤ |d-a|) :
    δ - ε₁ - ε₂ ≤ |pairDifference a b c d| := by
  have decomp : d-a = pairDifference a b c d + ((b-a)+(c-a)) := by
    unfold pairDifference
    ring
  have both := abs_add_le (b-a) (c-a)
  have tri := abs_add_le (pairDifference a b c d) ((b-a)+(c-a))
  rw [← decomp] at tri
  linarith

theorem pair_interaction_tol_sharp (ε₁ ε₂ δ : ℝ) (e₁ : 0 ≤ ε₁) (e₂ : 0 ≤ ε₂)
    (enough : ε₁+ε₂ ≤ δ) :
    |ε₁-0| = ε₁ ∧ |ε₂-0| = ε₂ ∧ |δ-0| = δ ∧
      |pairDifference 0 ε₁ ε₂ δ| = δ-ε₁-ε₂ := by
  have hd : 0 ≤ δ := by linarith
  have h : 0 ≤ δ - ε₁ - ε₂ := by linarith
  simp [e₁,e₂,hd,h,pairDifference]

/-- A fixed direct signal can support the same natural and singleton outputs. -/
def mixture (α s : ℝ) (a b c : Bool) := α*s + (1-α)*read3 s a b c

theorem natural_mixture_preserved (α : ℝ) {s : ℝ} (world : s = 1 ∨ s = -1)
    (a b c : Bool) (small : ¬ 2 ≤ votes a b c) :
    mixture α s a b c = s := by
  simp [mixture, read3_threshold world, small]
  ring

theorem group_mixture_gate (α : ℝ) {s : ℝ} (world : s = 1 ∨ s = -1)
    (a b c : Bool) (large : 2 ≤ votes a b c) :
    s * mixture α s a b c = 2*α - 1 := by
  simp only [mixture, read3_threshold world, if_pos large]
  rcases world with rfl | rfl <;> ring

theorem group_mixture_reverses_iff (α : ℝ) {s : ℝ} (world : s = 1 ∨ s = -1)
    (a b c : Bool) (large : 2 ≤ votes a b c) :
    s * mixture α s a b c < 0 ↔ α < 1/2 := by
  rw [group_mixture_gate α world a b c large]
  constructor <;> intro h <;> linarith

/-- At a relay, attend with equal positive mass to the source and its zero-valued self. -/
def relayValue (mass s : ℝ) := 2 * (mass*s + mass*0)/(mass+mass)

theorem relay_copy_uniform (mass s : ℝ) (live : 0 < mass) : relayValue mass s = s := by
  have nz : mass + mass ≠ 0 := by linarith
  unfold relayValue
  field_simp [nz]
  ring

/-- At the last row three tagged value channels have equal positive attention mass. -/
def readTyped (mass x y z : ℝ) : ℝ × ℝ × ℝ :=
  (3*(mass*x)/(mass+mass+mass), 3*(mass*y)/(mass+mass+mass), 3*(mass*z)/(mass+mass+mass))

theorem typed_read_uniform (mass x y z : ℝ) (live : 0 < mass) :
    readTyped mass x y z = (x,y,z) := by
  have nz : mass + mass + mass ≠ 0 := by linarith
  unfold readTyped
  congr 1 <;> field_simp [nz] <;> ring_nf

def uniformRelayCircuit (copyMass readMass s : ℝ) (a b c : Bool) : ℝ :=
  let relay := relayValue copyMass s
  let tokens := readTyped readMass (transferred relay a) (transferred relay b) (transferred relay c)
  majority3 tokens.1 tokens.2.1 tokens.2.2

/-- Realize the same coalition table with a uniform attention copy and three typed values. -/
theorem uniform_circuit_realizes_gadget (copyMass readMass s : ℝ)
    (copyLive : 0 < copyMass) (readLive : 0 < readMass) (a b c : Bool) :
    uniformRelayCircuit copyMass readMass s a b c = read3 s a b c := by
  simp only [uniformRelayCircuit, relay_copy_uniform copyMass s copyLive,
    typed_read_uniform _ _ _ _ readLive, read3]

end

end KAM.DistributedRelay
