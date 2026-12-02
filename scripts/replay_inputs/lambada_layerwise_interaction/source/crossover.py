"""Fixed E180 position carriers with a blinded transplant of six old source tokens."""
from itertools import product

from common import require
from distal_geometry import Decoder as Original, LETTERS, MODE_PARTS, scalar_audit
from geometry import raw_equal


PARTS = {f"center_{c}_slot_{s}_content_{d}": (c, s, d) for c,s,d in product(LETTERS,repeat=3)}
MODES = ("full", "local", *PARTS)
DIAGONAL = {"full":"full","local":"local", **{name:f"center_{c}_neighbors_{s}"
            for name,(c,s,d) in PARTS.items() if s==d}}


def inherited_mode(mode):
    if mode in ("full","local"):
        return mode
    c,s,_=PARTS[mode]
    return f"center_{c}_neighbors_{s}"


def transplant(batch, mode):
    if mode in DIAGONAL:
        return batch.ids
    _,slot,donor=PARTS[mode]
    receiver=batch.component_keys["neighbors_"+slot]
    donor_mask=batch.component_keys["neighbors_"+donor]
    out=batch.ids.clone()
    out[receiver]=batch.ids[donor_mask]
    return out


class Decoder(Original):
    def hidden(self,batch,mode,override=None,stock=False):
        require(mode in MODES and (not stock or mode=="full"),"Unknown E190 blinded branch")
        if override is None and mode not in DIAGONAL:
            override=transplant(batch,mode)
        return super().hidden(batch,inherited_mode(mode),override,stock)


def audit(torch, decoder, batch):
    scalar_audit(torch,batch)
    legacy=Original(torch,decoder.model,decoder.stack,decoder.precision)
    outcomes={}
    for mode in MODES:
        old_mode=inherited_mode(mode)
        logits=decoder.logits(batch,mode)
        require(bool(torch.isfinite(logits).all()),"Nonfinite crossover outputs")
        if mode in DIAGONAL:
            require(raw_equal(torch,logits,legacy.logits(batch,old_mode)),"Original diagonal decoder changed")
        if mode not in PARTS:
            continue
        c,s,d=PARTS[mode]
        live=batch.restored_keys[old_mode]
        carrier=transplant(batch,mode)
        dst=batch.component_keys["neighbors_"+s]
        src=batch.component_keys["neighbors_"+d]
        center=batch.component_keys["center_"+c]
        require(bool((dst.sum(1)==6).all() & (src.sum(1)==6).all()) and not bool((dst&center).any()) and
                bool((dst&live).equal(dst)) and not bool((dst&batch.local_keys).any()),
                "Transplant changed visible center, source width or local protection")
        require(torch.equal(carrier[dst],batch.ids[src]) and torch.equal(carrier[~dst],batch.ids[~dst]),
                "Ordered six-token identity or exact immutable carrier positions changed")
        if s!=d:
            require(not bool((src&live).any()),"Original donor keys remain visible after transplant")
            require(bool(((carrier!=batch.ids)&dst).any()),"Generated off-diagonal failed to move any token")
        excluded=batch.valid&~live
        require(bool(excluded.any()),"Masked negative control is empty")
        invisible=carrier.clone()
        invisible[excluded]=(invisible[excluded]%37)+100
        require(raw_equal(torch,logits,decoder.logits(batch,mode,override=invisible)),
                "Unavailable keys affected post-transplant projection")
        enabled=carrier.clone()
        enabled[dst]=(enabled[dst]%37)+100
        require(not raw_equal(torch,logits,decoder.logits(batch,mode,override=enabled)),
                "Enabled old donor tokens do not affect generated projection")
        outcomes[mode]={"ordered_six_and_dest_only":True,"masked_key_mutation_exact":True,
                        "enabled_donor_mutation_changed_projection":True,
                        "no_original_copy_available_if_distinct":True,"dtype":str(logits.dtype)}
    return {"eight_modes_passed":len(outcomes)==8,"exact_legacy_diagonals_and_controls":True,"branches":outcomes}
