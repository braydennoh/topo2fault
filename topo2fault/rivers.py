"""The 15 river profiles of the paper.

data/profiles/river_NN.csv: x along the river's MFT-normal section (km), s along the channel (km), channel elevation z
(m) from the Copernicus GLO-30 DEM along the snapped channel, and the drainage area A of the segment to the next point
(m^2) from the HydroRIVERS network.  load() returns them as the inversion uses them: the channel elevation made
non-decreasing upstream (envelope), node weights from the point spacing, and the Karnali without its upstream 30 km.
"""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .inversion import envelope

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CUT_UPSTREAM_KM = {7: 30.0}        # Karnali: its upstream 30 km are left out, as in the paper


def names():
    return pd.read_csv(os.path.join(DATA, "profiles", "rivers.csv")).set_index("river")["name"].to_dict()


def load(rid):
    df = pd.read_csv(os.path.join(DATA, "profiles", f"river_{rid:02d}.csv"))
    x = df["x_km"].to_numpy(float)
    n = x.size
    cut = CUT_UPSTREAM_KM.get(rid, 0.0)
    if cut > 0.0:
        beyond = x > x.max() - cut
        n = int(np.argmax(beyond))                          # first point beyond the limit
        assert beyond[n:].all() and n > 10, "the points beyond the upstream limit are not one stretch at the end"
    s = df["s_km"].to_numpy(float)[:n]
    ds = np.abs(np.diff(s)) * 1000.0
    w = np.r_[ds[0], 0.5 * (ds[1:] + ds[:-1]), ds[-1]]
    return SimpleNamespace(name=names()[rid], x_uplift_coord_order=x[:n],
                           Zobs_order=envelope(df["z_m"].to_numpy(float)[:n]), s_km_model=s, ds_m=ds,
                           A_mid=df["A_seg_m2"].to_numpy(float)[: n - 1], w_node=w / w.mean())
