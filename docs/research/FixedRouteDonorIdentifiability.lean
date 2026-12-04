/-!
## What a fixed-route donor swap identifies

A two-choice reader can follow both donor facts using an external recipient
fact and a match bit from the donor intervention. The bit does not determine
the donor fact by itself across recipient contexts. The first fixture gives
exact signed margins, including under reversal of the two options.

For a fixed recipient context and deterministic reader, two donors with the
same gate input produce the same answer if the reader receives only that
gate input from the donor. Two distinct alternatives in a three-choice task
can test that restricted explanation. The equality of gate inputs is an
assumption about the tested pair, not a property of arbitrary gates.
-/

namespace KAM.FixedRouteDonorIdentifiability

universe u v w x

/-- The donor changes a compatibility bit. The context supplies the recipient. -/
def matchGate {Fact : Type u} [DecidableEq Fact] (recipient donor : Fact) : Bool :=
  decide (recipient = donor)

def factSign (fact : Bool) : Int := if fact then 1 else -1

def orderSign (reversed : Bool) : Int := if reversed then -1 else 1

/-- Gain is nonnegative. The two signed terms use the same external route
carrying the recipient's fact. Only the gain is supplied by the donor. -/
def gateMargin (recipient donor reversed : Bool) : Int :=
  let gain : Int := if matchGate recipient donor then 2 else 0
  let external := factSign recipient
  orderSign reversed * (gain * external - external)

def directMargin (donor reversed : Bool) : Int := orderSign reversed * factSign donor

/-- An actual donor fact and a compatibility-only local intervention give
identical margins on all binary recipients, donors and option orders. -/
theorem binary_margin_ambiguity (recipient donor reversed : Bool) :
    gateMargin recipient donor reversed = directMargin donor reversed := by
  cases recipient <;> cases donor <;> cases reversed <;> decide

/-- In both mirrors, the compatible gate fixture strictly follows the donor. -/
theorem binary_strict_donor_following (recipient donor reversed : Bool) :
    directMargin donor reversed * gateMargin recipient donor reversed = 1 := by
  cases recipient <;> cases donor <;> cases reversed <;> decide

/-- A context-independent decoder cannot recover the donor label from the
local match bit. The same matching state occurs for opposite donor labels. -/
theorem match_bit_has_no_recipient_independent_decoder (decode : Bool → Bool) :
    ¬ ∀ recipient donor, decode (matchGate recipient donor) = donor := by
  intro exactDecode
  have missing : decode true = false := exactDecode false false
  have present : decode true = true := exactDecode true true
  cases missing.symm.trans present

/-- Only the gate delivers information from the donor to this deterministic
readout. The shared context may otherwise contain arbitrary information. -/
def gateOnly {Context : Type u} {Donor : Type v} {Gate : Type w} {Answer : Type x}
    (gate : Context → Donor → Gate)
    (read : Context → Gate → Answer) (context : Context) (donor : Donor) : Answer :=
  read context (gate context donor)

theorem same_context_and_gate_same_answer
    {Context : Type u} {Donor : Type v} {Gate : Type w} {Answer : Type x}
    (gate : Context → Donor → Gate) (read : Context → Gate → Answer)
    (context : Context) (left right : Donor) (sameGate : gate context left = gate context right) :
    gateOnly gate read context left = gateOnly gate read context right := by
  exact congrArg (read context) sameGate

/-- At a shared context with equal gate input, a gate-only reader cannot
produce both required outputs when the two donor facts have distinct answers. -/
theorem controlled_donors_separate_gate_only
    {Context : Type u} {Donor : Type v} {Gate : Type w} {Answer : Type x}
    (gate : Context → Donor → Gate) (read : Context → Gate → Answer)
    (context : Context) (left right : Donor) (leftAnswer rightAnswer : Answer)
    (sameGate : gate context left = gate context right) (distinct : leftAnswer ≠ rightAnswer) :
    ¬ (gateOnly gate read context left = leftAnswer ∧
       gateOnly gate read context right = rightAnswer) := by
  rintro ⟨leftFollows, rightFollows⟩
  have equalOutput := same_context_and_gate_same_answer gate read context left right sameGate
  exact distinct (leftFollows.symm.trans (equalOutput.trans rightFollows))

inductive ThreeFact where
  | recipient
  | alternateOne
  | alternateTwo
  deriving DecidableEq

def directAnswer (_ : ThreeFact) (donor : ThreeFact) : ThreeFact := donor

/-- The actual donor read can select both alternatives. A reader given only
the match/mismatch bit cannot follow both at this fixed recipient. -/
theorem three_way_alternatives_separate_match_gate (read : ThreeFact → Bool → ThreeFact) :
    directAnswer .recipient .alternateOne = .alternateOne ∧
    directAnswer .recipient .alternateTwo = .alternateTwo ∧
    ¬ (gateOnly matchGate read .recipient .alternateOne = .alternateOne ∧
       gateOnly matchGate read .recipient .alternateTwo = .alternateTwo) := by
  refine ⟨rfl, rfl, controlled_donors_separate_gate_only matchGate read
    .recipient .alternateOne .alternateTwo .alternateOne .alternateTwo ?_ ?_⟩
  · decide
  · decide

#print axioms binary_margin_ambiguity
#print axioms binary_strict_donor_following
#print axioms match_bit_has_no_recipient_independent_decoder
#print axioms same_context_and_gate_same_answer
#print axioms controlled_donors_separate_gate_only
#print axioms three_way_alternatives_separate_match_gate

end KAM.FixedRouteDonorIdentifiability
