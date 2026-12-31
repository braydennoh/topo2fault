"""Table 1 of the paper: the fault geometry inverted from each of the 15 river profiles.

    python run_table1.py            (about 20 s)  ->  results/table1.csv
"""
import os

import numpy as np
import pandas as pd

from topo2fault import inversion, rivers

rows = []
for rid in range(1, 16):
    d = rivers.load(rid)
    R = inversion.fit(d, mn=inversion.MN, ell=inversion.ELL)
    rows.append(dict(river=rid, name=d.name, **inversion.table_row(R)))
T = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
T.to_csv(os.path.join("results", "table1.csv"), index=False, float_format="%.3f")
r = lambda v: int(np.round(v))
print(" #  river           bedrock reach  RMSE (m)  ramp (km)        peak dip (deg)  depth at 200 km (km)")
for t in rows:
    print("%2d  %-14s  %3d-%-3d        %3d      %3d (%3d-%3d)    %2d (%2d-%2d)       %2d"
          % (t["river"], t["name"], r(t["reach_lo_km"]), r(t["reach_hi_km"]), r(t["rmse_m"]), r(t["ramp_mid_km"]),
             r(t["ramp_lo_km"]), r(t["ramp_hi_km"]), r(t["peak_dip_deg"]), r(t["peak_dip_lo_deg"]),
             r(t["peak_dip_hi_deg"]), r(t["depth_200_km"])))
