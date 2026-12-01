import Mathlib.Data.Fin.Basic

/-!
A third codename can use the existing tag byte while preserving the two
already authenticated encodings and the distinct zero vacancy value.
-/

namespace KAM.BookwormTagExtension

inductive Legacy where
  | sid
  | trixie
  deriving DecidableEq

inductive Codename where
  | sid
  | trixie
  | bookworm
  deriving DecidableEq

abbrev Byte := Fin 256

def embed : Legacy → Codename
  | .sid => .sid
  | .trixie => .trixie

def oldTag : Legacy → Byte
  | .sid => 1
  | .trixie => 2

def tag : Codename → Byte
  | .sid => 1
  | .trixie => 2
  | .bookworm => 3

def decode (byte : Byte) : Option Codename :=
  if byte = 1 then some .sid else
    if byte = 2 then some .trixie else
      if byte = 3 then some .bookworm else none

theorem old_frame_unchanged (code : Legacy) (body : List Byte) :
    tag (embed code) :: body = oldTag code :: body := by
  cases code <;> rfl

theorem all_tags_roundtrip (code : Codename) : decode (tag code) = some code := by
  cases code <;> decide

theorem active_tags_injective : Function.Injective tag := by
  intro left right h
  have a := all_tags_roundtrip left
  rw [h, all_tags_roundtrip right, Option.some.injEq] at a
  exact a.symm

theorem vacant_tag_stays_unassigned : decode 0 = none := by decide

end KAM.BookwormTagExtension
