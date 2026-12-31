"""Interseismic coupling and slip rate fitted to the geodetic rates on each river's inverted fault (Section 2.4).

    python run_coupling.py          (about 5 min)  ->  results/coupling.csv
"""
import os

import numpy as np
import pandas as pd

from topo2fault import coupling, cycle, geodesy, inversion, rivers

rows = []
for rid in range(1, 16):
    d = rivers.load(rid)
    R = inversion.fit(d, mn=inversion.MN, ell=inversion.ELL)
    F = inversion.fault(R["nodes"], R["r"], inversion.THETA0, inversion.N_EXP, xmax=255.0)
    xk, zk, a_rad, _, _ = cycle.build_discretized_mht(F["xf"], F["zf"], ds_km=0.4)
    g = geodesy.load(rid)
    fj = coupling.solve_gls_grid(g, xk, zk, a_rad, use_vertical=True)
    rows.append(dict(river=rid, name=d.name, slip_mm_yr=fj["s_map"], xi05_km=fj["xi_map"], W_km=fj["W_map"],
                     x_coupling05_km_p16=fj["xc05_q"][0], x_coupling05_km=fj["xc05_q"][1],
                     x_coupling05_km_p84=fj["xc05_q"][2], slip_p16=fj["s_q"][0], slip_p84=fj["s_q"][2],
                     rms_h_mm_yr=fj["rms_h"], rms_gnss_v_mm_yr=fj["rms_vg"], rms_cont_v_mm_yr=fj["rms_vc"],
                     continuous_data=g["cont_kind"]))
    print("%2d  %-14s  slip %.1f mm/yr  coupling 0.5 at x = %.0f km (%.0f-%.0f)  W %.0f km"
          % (rid, d.name, fj["s_map"], fj["xc05_q"][1], fj["xc05_q"][0], fj["xc05_q"][2], fj["W_map"]))
os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join("results", "coupling.csv"), index=False, float_format="%.4f")
