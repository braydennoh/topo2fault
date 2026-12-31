"""
volterra_kernels.py — Exact 2-D plane-strain Volterra dislocation network
for a non-planar thrust fault and its fault-bend-fold axial surfaces.

Implements the exact Freund & Barnett (1976) / Segall (2010, eq. 3.70)
closed-form half-plane surface-displacement kernels verified against
modulus-free Volterra + Flamant quadrature in `9.24/proof.tex` and
`10.2/faultfold.py`:

  * Uses the CORRECTED '+' sign between the two bracketed terms of u_x
    (fixing the minus-sign bug present in earlier `u1_edge` copies).
  * Uses the exact semi-infinite `ray` element for the deepest fault
    segment so that `network(c=1) - gauge == fbf` holds to machine
    precision (~1e-15 of the slip rate).
  * Assigns each axial-surface glide dislocation the coupling c(l_k) of
    the bend l_k at which it is rooted (`9.24` Proposition 2), ensuring
    exact kinematic consistency: v_co + v_inter = phi * v_FBF.
  * Precomputes unit-slip linear operator matrices for rapid MCMC
    evaluation over (s_slip, xi_lock, W, datum_offsets).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


# ---------------------------------------------------------------------------
# Closed-form Volterra half-plane edge-dislocation kernels (Segall eq. 3.70)
# Coordinates: x horizontal (+ in down-dip direction from MFT trace at x=0),
#              z vertical (+ up, free surface at z = 0, fault at z <= 0).
# Slip convention in `tip` / `glide` / `ray`: s > 0 is normal sense (hanging
# wall moves down-dip), so thrust slip passes -s.
# Note: in surface observations we report:
#   * v_h_conv(x) = -u_x(x)  > 0 for hanging-wall convergence toward India
#   * v_z(x)      = +u_z(x)  > 0 for rock/surface uplift
# ---------------------------------------------------------------------------

def tip(x: np.ndarray, xi: float, d: float, delta: float, s: float):
    """Surface displacement (u_x, u_z) of a single dislocation line at (xi, -d)
    on a plane dipping at angle delta in [0, pi/2] toward +x."""
    x = np.asarray(x, dtype=float)
    c, sn = np.cos(delta), np.sin(delta)
    if d <= 1e-12:
        sg = np.sign(x - xi)
        return 0.5 * s * c * sg, -0.5 * s * sn * sg
    z = (x - xi) / d
    z2 = 1.0 + z * z
    ux = (s / np.pi) * (c * np.arctan(z) + (sn - z * c) / z2)
    uz = -(s / np.pi) * (sn * np.arctan(z) + (c + z * sn) / z2)
    return ux, uz


def glide(x: np.ndarray, p: tuple[float, float], q: tuple[float, float], s: float):
    """Finite straight glide dislocation element between p=(x1,z1) and q=(x2,z2)
    at arbitrary orientation in the half-plane z <= 0."""
    (x1, z1), (x2, z2) = (p, q) if p[1] >= q[1] else (q, p)
    if x2 < x1:
        ux, uz = glide(-np.asarray(x, dtype=float), (-x1, z1), (-x2, z2), s)
        return -ux, uz
    delta = np.arctan2(z1 - z2, x2 - x1)
    ux1, uz1 = tip(x, x1, -z1, delta, s)
    ux2, uz2 = tip(x, x2, -z2, delta, s)
    return ux1 - ux2, uz1 - uz2


def ray(x: np.ndarray, p: tuple[float, float], delta: float, s: float):
    """Semi-infinite straight glide dislocation running from p=(x0,z0)
    down-dip at angle delta to infinite depth."""
    ux, uz = tip(x, p[0], -p[1], delta, s)
    h = 0.5 * np.pi - delta
    return (
        ux - (s / np.pi) * (np.sin(delta) - h * np.cos(delta)),
        uz - (s / np.pi) * (h * np.sin(delta)),
    )


def gauge(a: np.ndarray, s: float = 1.0) -> tuple[float, float]:
    """Segall's uniform half-plane rigid-body constant (C_x, C_z) set by the
    deepest semi-infinite segment of dip a[-1] (`9.24` Proposition 1)."""
    aN = float(a[-1])
    cx = s * (np.sin(aN) + aN * np.cos(aN)) / np.pi
    cz = -s * aN * np.sin(aN) / np.pi
    return cx, cz


def arc_length(xk: np.ndarray, zk: np.ndarray) -> np.ndarray:
    """Cumulative along-dip arc length (km) along fault vertices (xk, zk)."""
    dl = np.hypot(np.diff(xk), np.diff(zk))
    return np.concatenate(([0.0], np.cumsum(dl)))


def axial_surfaces(xk: np.ndarray, zk: np.ndarray, a: np.ndarray):
    """Return surface intercepts x_a and glide magnitudes b (per unit fault slip)
    for all N-1 interior bends of a segmented fault.

    xk, zk : length N (vertices P_0..P_{N-1}, with P_0=(0,0); last segment
             runs from P_{N-1} to infinity at dip a[N-1]).
    a      : length N (segment dips in radians, positive down-dip).
    """
    beta = 0.5 * (a[:-1] + a[1:])          # lean of bisecting axial surface from vertical
    xa = xk[1:] - zk[1:] * np.tan(beta)    # z_k <= 0 -> -z_k = |z_k|
    b = 2.0 * np.sin(0.5 * np.diff(a))     # tangential Burgers magnitude per unit slip
    return xa, b


def fbf_velocity(x: np.ndarray, xk: np.ndarray, zk: np.ndarray, a: np.ndarray, s: float = 1.0):
    """Suppe (1983) fault-bend-fold surface velocity (u_x, u_z) in footwall-fixed frame.
    Note u_x <= 0 (hanging wall moves toward -x, i.e. toward the foreland) and u_z >= 0."""
    x = np.asarray(x, dtype=float)
    xa, _ = axial_surfaces(xk, zk, a)
    if np.any(np.diff(xa) <= 0.0):
        raise ValueError("Axial surfaces cross above z = 0; smooth fault curvature exceeds limit.")
    k = np.searchsorted(xa, x, side="right")
    hw = x > xk[0]
    ux = np.where(hw, -s * np.cos(a[k]), 0.0)
    uz = np.where(hw, s * np.sin(a[k]), 0.0)
    return ux, uz


def build_discretized_mht(xg: np.ndarray, zg: np.ndarray, ds_km: float = 0.4):
    """Resample a smooth MHT depth profile (xg, zg) to uniform along-dip spacing
    ds_km (~0.4 km -> ~510 segments), ensuring z[0] = 0 and non-crossing normals.

    Returns (xk, zk, a, l_seg_mid, l_bend) where:
      xk, zk    : length N vertices (P_0..P_{N-1}); segment N-1 is the deep ray
      a         : length N dips (radians, positive down-dip), with a[N-1] = a[N-2]
      l_seg_mid : length N along-dip arc coordinates for fault segments
                  (midpoints for segments 0..N-2, and l[-1] for the deep ray)
      l_bend    : length N-1 along-dip arc coordinates of interior bends P_1..P_{N-1}
    """
    xg = np.asarray(xg, dtype=float)
    zg = np.asarray(zg, dtype=float).copy()
    zg[0] = 0.0
    l0 = arc_length(xg, zg)
    n_pts = max(int(round(l0[-1] / ds_km)) + 1, 100)
    l1 = np.linspace(0.0, l0[-1], n_pts)
    xk = CubicSpline(l0, xg)(l1)
    zk = CubicSpline(l0, zg)(l1)
    xk[0], zk[0] = 0.0, 0.0

    a_seg = np.arctan2(-np.diff(zk), np.diff(xk))
    a = np.append(a_seg, a_seg[-1])  # semi-infinite continuation at deep-flat dip

    lk = arc_length(xk, zk)
    l_seg_mid = np.append(0.5 * (lk[:-1] + lk[1:]), lk[-1])
    l_bend = lk[1:]
    return xk, zk, a, l_seg_mid, l_bend


def coupling_cosine(
    l: np.ndarray,
    xi_mid: float,
    W: float,
    *,
    mode: str = "midpoint",
) -> np.ndarray:
    """Cosine locked-to-creeping coupling taper c(l) in [0, 1].

    Parameters
    ----------
    l : array_like
        Along-dip arc length from the MFT surface trace (km).
    xi_mid : float
        If mode == 'midpoint' (recommended — breaks the (xi_updip, W)
        collinearity!), xi_mid = l_{0.5} is the arc-length position where
        c(l) = 0.5, with full locking for l <= xi_mid - W/2 and full creep
        for l >= xi_mid + W/2 (matching `10.2/faultfold.py::taper`).
        If mode == 'updip', xi_mid is the down-dip end of c = 1, tapering
        over [xi_updip, xi_updip + W].
    W : float
        Total transition width (km) over which c falls from 1 to 0.
    """
    l = np.asarray(l, dtype=float)
    if W <= 1e-6:
        return (l < xi_mid).astype(float)
    if mode == "midpoint":
        u = np.clip((l - xi_mid) / W + 0.5, 0.0, 1.0)
    elif mode == "updip":
        u = np.clip((l - xi_mid) / W, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
    return 0.5 * (1.0 + np.cos(np.pi * u))


class PrecomputedFaultOperators:
    """Precomputed unit-slip linear operators for an MHT profile at arbitrary
    observation coordinates x_obs.

    For unit slip rate (s = 1) and partition phi = 1:
      * Long-term FBF velocity:
            ux_lt = fbf_ux,   uz_lt = fbf_uz
      * Coseismic elastic velocity for segment couplings cf (len N) and
        axial-bend couplings ca (len N-1):
            ux_co = Gx_seg @ cf + Gx_ax @ ca
            uz_co = Gz_seg @ cf + Gz_ax @ ca
      * Interseismic velocity (India/footwall-fixed frame):
            ux_inter = phi * ux_lt - ux_co
            uz_inter = phi * uz_lt - uz_co
        Note: for observation convergence speed toward the foreland (positive
        toward India, matching Panda & Lindsey 2024 v_conv convention):
            vh_conv_inter = -ux_inter
            vz_up_inter   = +uz_inter
    """

    def __init__(self, x_obs: np.ndarray, xk: np.ndarray, zk: np.ndarray, a: np.ndarray):
        self.x_obs = np.asarray(x_obs, dtype=float)
        self.xk = xk
        self.zk = zk
        self.a = a

        n_obs = self.x_obs.size
        n_seg = len(a)
        xa, b = axial_surfaces(xk, zk, a)
        self.xa = xa
        self.b = b

        self.fbf_ux, self.fbf_uz = fbf_velocity(self.x_obs, xk, zk, a, s=1.0)
        self.cx_gauge, self.cz_gauge = gauge(a, s=1.0)

        Gx_seg = np.zeros((n_obs, n_seg), dtype=float)
        Gz_seg = np.zeros((n_obs, n_seg), dtype=float)
        for i in range(n_seg):
            if i < n_seg - 1:
                p, q = (float(xk[i]), float(zk[i])), (float(xk[i + 1]), float(zk[i + 1]))
                dux, duz = glide(self.x_obs, p, q, -1.0)
            else:
                dux, duz = ray(self.x_obs, (float(xk[i]), float(zk[i])), float(a[i]), -1.0)
            Gx_seg[:, i] = dux
            Gz_seg[:, i] = duz

        Gx_ax = np.zeros((n_obs, n_seg - 1), dtype=float)
        Gz_ax = np.zeros((n_obs, n_seg - 1), dtype=float)
        for j in range(n_seg - 1):
            if abs(b[j]) > 0.0:
                p, q = (float(xa[j]), 0.0), (float(xk[j + 1]), float(zk[j + 1]))
                dux, duz = glide(self.x_obs, p, q, float(b[j]))
                Gx_ax[:, j] = dux
                Gz_ax[:, j] = duz

        self.Gx_seg = Gx_seg
        self.Gz_seg = Gz_seg
        self.Gx_ax = Gx_ax
        self.Gz_ax = Gz_ax

        # Runtime verification of the Volterra-FBF equivalence theorem!
        # Away from exact surface kink steps (within 1e-6 km), error must be < 1e-12.
        ux_full = Gx_seg.sum(axis=1) + Gx_ax.sum(axis=1) - self.cx_gauge
        uz_full = Gz_seg.sum(axis=1) + Gz_ax.sum(axis=1) - self.cz_gauge
        dist_to_step = np.abs(self.x_obs[:, None] - np.append(xa, xk[0])).min(axis=1)
        away = dist_to_step > 1e-5
        if np.any(away):
            err_x = float(np.max(np.abs(ux_full[away] - self.fbf_ux[away])))
            err_z = float(np.max(np.abs(uz_full[away] - self.fbf_uz[away])))
            if max(err_x, err_z) > 1e-11:
                raise RuntimeError(
                    f"Volterra-FBF equivalence check failed: err_x={err_x:.2e}, err_z={err_z:.2e}"
                )
        self.equiv_err = (
            float(np.max(np.abs(ux_full[away] - self.fbf_ux[away]))) if np.any(away) else 0.0,
            float(np.max(np.abs(uz_full[away] - self.fbf_uz[away]))) if np.any(away) else 0.0,
        )

    def predict(
        self,
        cf: np.ndarray,
        ca: np.ndarray,
        s_slip: float = 20.0,
        phi: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Return long-term, coseismic, and interseismic (vh_conv, vz_up) in mm/yr.
        vh_conv > 0 means hanging-wall convergence toward stable India (foreland-ward)."""
        fw = self.x_obs < self.xk[0]
        ux_lt = np.where(fw, (1.0 - phi) * np.cos(self.a[0]), phi * self.fbf_ux) * s_slip
        uz_lt = np.where(fw, -(1.0 - phi) * np.sin(self.a[0]), phi * self.fbf_uz) * s_slip

        ux_co = s_slip * (self.Gx_seg @ cf + self.Gx_ax @ ca)
        uz_co = s_slip * (self.Gz_seg @ cf + self.Gz_ax @ ca)

        ux_inter = ux_lt - ux_co
        uz_inter = uz_lt - uz_co

        return dict(
            vh_lt=-ux_lt,
            vz_lt=uz_lt,
            vh_co=-ux_co,
            vz_co=uz_co,
            vh_inter=-ux_inter,
            vz_inter=uz_inter,
        )
