"""Exercise policy engagement boundaries without checkpoints or Torch."""
from types import SimpleNamespace

from run_e376 import ARM_ORDER, engagement


def fixture(edit_active, strength, scale, stock, tangent, radial):
    return SimpleNamespace(
        edit_active=edit_active, strength=strength, scale=scale, stock_norm=stock,
        cross_norms=(tangent+radial,tangent,radial),
    )


def inspect(row):
    return tuple(engagement(arm,row) for arm in ARM_ORDER)


def main():
    checks=(
        (fixture(False,0.,1.,0.,0.,0.),(False,False,False,False,False)),
        (fixture(False,0.,1.,1.,.2,.2),(False,False,False,False,False)),
        (fixture(True,1.,1.,1.,.02,.021),(True,True,False,True,False)),
        (fixture(False,.5,2.,1.,.021,.02),(False,False,True,False,True)),
        (fixture(True,.25,1.02,2.,.3,.001),(True,True,True,False,True)),
        (fixture(True,1.,.75,1.,.2,.2),(True,True,True,True,True)),
    )
    for edit,expected in checks:
        assert inspect(edit)==expected
    print("E376 engagement 30 assertions pass across six generated states")


if __name__=="__main__":
    main()
