"""Exact shortlist-mass and conditional-probability factorization."""
import torch


def outcome_mass(mass, inside):
    return torch.where(inside, mass, 1-mass)


def losses(probability, mass, inside):
    """Split realized NLL into the Bernoulli event and conditional token terms."""
    membership = outcome_mass(mass, inside)
    assert bool((membership > 0).all() and (probability > 0).all())
    assert bool((probability <= membership+1e-7).all())
    decision = -membership.log()
    conditional = -(probability/membership).log()
    torch.testing.assert_close(decision+conditional,-probability.log(),rtol=0,atol=2e-12)
    return decision,conditional


def replace_mass(probability, previous_mass, new_mass, inside):
    """Keep both conditional distributions fixed under a new support probability."""
    return probability * (outcome_mass(new_mass,inside)/outcome_mass(previous_mass,inside))


def fixture():
    lexical = torch.tensor([[.17,.24,.35,.24],[.4,.23,.21,.16]],dtype=torch.float64)
    alternate = torch.tensor([[.10,.15,.52,.23],[.46,.18,.28,.08]],dtype=torch.float64)
    support = torch.tensor([[True,False,True,False],[True,False,False,True]])
    old=(lexical*support).sum(-1,keepdim=True)
    new=(alternate*support).sum(-1,keepdim=True)
    changed=replace_mass(lexical,old,new,support)
    torch.testing.assert_close(changed.sum(-1),torch.ones(2,dtype=torch.float64))
    torch.testing.assert_close((changed*support).sum(-1,keepdim=True),new)
    a,b=losses(lexical,old,support)
    c,d=losses(changed,new,support)
    torch.testing.assert_close(b,d,atol=1e-14,rtol=0)
    torch.testing.assert_close(c-a,lexical.log()-changed.log(),atol=1e-14,rtol=0)
    print("Full probability mass, both conditionals, and exact NLL identities verified.")


if __name__=="__main__":
    fixture()
