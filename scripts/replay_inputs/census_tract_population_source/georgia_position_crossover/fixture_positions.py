"""Check rotation-paired uncertainty and unchanged denominators on competence failure."""
import numpy as np

from position_statistics import paired_grade


def main():
    base=np.arange(24).reshape(-1,1)
    values=base+np.asarray([0.,-1.,-2.,-3.])
    stock=np.full((24,4),36)
    result=paired_grade(values,values,stock)
    primary=result["primary_first_minus_later_adjusted"]
    assert primary["mean_native_logits"]==2.
    assert primary["paired_percentile_ci95"]==[2.,2.]
    assert result["decision"]=="first_row_attenuation"
    mirrored=paired_grade(-values,-values,stock)
    assert mirrored["decision"]=="first_row_amplification"
    stock[0,3]=35
    stopped=paired_grade(values,values,stock)
    assert stopped["decision"]=="descriptive_stock_gate_missed"
    assert stopped["primary_first_minus_later_adjusted"]==primary
    assert stopped["full_county_views_by_position"]==24*36
    print("Paired county contrasts, direction and competence handling passed.")


if __name__=="__main__":
    main()
