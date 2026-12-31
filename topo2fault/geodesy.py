"""Geodetic rates projected on each river's section, as the joint fits of the paper use them.

data/geodesy/river_NN.npz: xh, vh, sh_eff     India-fixed horizontal GNSS (Panda et al., 2024, Data Set S1): distance from
                                              the MFT (km), convergence rate and effective 1-sigma (mm/yr)
                           xvg, vzg, svg_eff  three-dimensional GNSS vertical rates (Elliott et al., 2026)
                           xc, vzc, svc_eff,  continuous vertical rates in bins along the section: GNSS-tied Sentinel-1
                           cov_c              InSAR (Elliott et al., 2026) or pre-Gorkha leveling (Jackson & Bilham,
                                              1994), with the covariance of their spatially correlated noise
                           cont_kind, name, rid, lon
The raw data are those of the cited studies; these files hold only what was projected from them.
"""
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load(rid):
    z = np.load(os.path.join(DATA, "geodesy", f"river_{rid:02d}.npz"), allow_pickle=False)
    g = {k: z[k] for k in z.files}
    for k in ("name", "cont_kind"):
        g[k] = str(g[k])
    g["rid"] = int(g["rid"])
    return g
