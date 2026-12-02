"""Print the frozen metadata request plan offline."""
from prospect_e383 import canonical, load_frame, plan

if __name__ == "__main__":
    print(canonical(plan(load_frame())).decode("ascii"))
