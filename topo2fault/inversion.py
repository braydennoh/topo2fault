"""Linear inversion of a river profile for fault geometry (Noh and Meade, Sections 2.1-2.2).

The channel profile is z = z0 + M k, with k the channel steepness, piecewise linear between nodes every H km, and M the
stream-power operator (drainage area normalized by its mean, exponent -m/n).  k is found by linear least squares with a
Gaussian-process prior on k - k_ref (Matern 3/2, correlation length ell, standard deviation SIG_P k_ref), where k_ref is
the mean steepness of the downstream REF km of the bedrock reach, taken to lie above the frontal flat.  The fault dip
then follows from sin(theta) / sin(theta_0) = (k / k_ref)^n (Equation 3 of the paper).

Functions copied unchanged from the code used for the paper (12.10/anchored_flat/prior_inversion.py and
uplift_pattern_linear.py; pattern() is the first-pass fit that sets the noise level and k_ref).
"""
import numpy as np
from scipy.optimize import lsq_linear

H, XEND, XPLOT, REF = 2.5, 280.0, 240.0, 15.0
SIG_P = 4.0                                    # prior standard deviation of k / k_ref
THETA0, N_EXP, MN, ELL = 5.0, 2.0 / 3.0, 0.5, 10.0   # the paper's frontal flat dip, slope exponent, m/n, prior length (km)


def pattern(d, mn, dx_node=5.0, lam=1e-3):
    """Non-negative least squares for g at fixed points.  Returns nodes, g,
    its 1-sigma, the predicted profile and the RMSE."""
    x = d.x_uplift_coord_order
    lo, hi = float(x.min()), float(x.max())
    nodes = np.arange(np.floor(lo / dx_node) * dx_node, hi + dx_node, dx_node)
    xmid = 0.5 * (x[1:] + x[:-1])
    # hat functions at the channel mid points
    Phi = np.zeros((xmid.size, nodes.size))
    j = np.clip(np.searchsorted(nodes, xmid) - 1, 0, nodes.size - 2)
    t = (xmid - nodes[j]) / (nodes[j + 1] - nodes[j])
    Phi[np.arange(xmid.size), j] = 1.0 - t
    Phi[np.arange(xmid.size), j + 1] = t
    wseg = (d.A_mid / d.A_mid.mean()) ** (-mn) * d.ds_m       # area term * ds
    M = np.vstack([np.zeros(nodes.size), np.cumsum(Phi * wseg[:, None], axis=0)])
    y = d.Zobs_order - d.Zobs_order[0]
    sw = np.sqrt(d.w_node)
    A = M * sw[:, None]
    b = y * sw
    # weak second-difference smoothing, scaled to the data term
    D2 = np.diff(np.eye(nodes.size), 2, axis=0)
    scale = np.sqrt(lam) * np.linalg.norm(A) / max(np.linalg.norm(D2), 1e-12)
    res = lsq_linear(np.vstack([A, scale * D2]), np.r_[b, np.zeros(D2.shape[0])],
                     bounds=(0.0, np.inf))
    g = res.x
    zp = d.Zobs_order[0] + M @ g
    r = d.Zobs_order - zp
    rmse = float(np.sqrt(np.mean(r ** 2)))
    # linear error estimate.  Residuals are correlated along the channel, so the
    # number of independent data is taken as one per kilometre of channel:
    # the variance is larger by N / n_eff than for independent points.
    n_eff = max(d.s_km_model[-1], nodes.size + 1)
    s2 = np.sum(d.w_node * r ** 2) / np.sum(d.w_node) * (len(r) / n_eff)
    cov = s2 * np.linalg.pinv(A.T @ A + (scale ** 2) * D2.T @ D2)
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    return dict(nodes=nodes, g=g, sig=sig, z_pred=zp, rmse=rmse, lo=lo, hi=hi)


def envelope(z):
    return np.minimum.accumulate(z[::-1])[::-1]


def operator(d, mn, nodes):
    """z - z0 = M k, with k piecewise linear between the nodes."""
    x = d.x_uplift_coord_order
    xmid = 0.5 * (x[1:] + x[:-1])
    N = nodes.size
    j = np.clip(np.searchsorted(nodes, xmid) - 1, 0, N - 2)
    t = (xmid - nodes[j]) / (nodes[j + 1] - nodes[j])
    Phi = np.zeros((xmid.size, N))
    ar = np.arange(xmid.size)
    Phi[ar, j] = 1.0 - t
    Phi[ar, j + 1] = t
    wseg = (d.A_mid / d.A_mid.mean()) ** (-mn) * d.ds_m
    return np.vstack([np.zeros(N), np.cumsum(Phi * wseg[:, None], axis=0)])


def resid_corr_length(d, P):
    """Distance along the channel (km) over which the residuals of fit P fall to 1/e."""
    r = d.Zobs_order - P["z_pred"]
    r = r - r.mean()
    n = r.size
    f = np.fft.rfft(r, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / ac[0]
    ds = float(np.median(np.abs(np.diff(d.s_km_model))))
    return max(float(np.argmax(ac < np.exp(-1))) * ds, ds)


def prior_rows(N, h, ell, s, kind="matern32"):
    """Square root of the prior precision of a stationary process of standard deviation s.
    ou: exponential covariance.  matern32: (1 + d/ell) exp(-d/ell), a critically damped
    second-order autoregression f_j = 2 phi f_(j-1) - phi^2 f_(j-2) + e_j."""
    phi = np.exp(-h / ell)
    Lp = np.zeros((N, N))
    if kind == "ou":
        Lp[0, 0] = 1.0 / s
        q = 1.0 / (s * np.sqrt(1.0 - phi * phi))
        i = np.arange(1, N)
        Lp[i, i] = q
        Lp[i, i - 1] = -phi * q
        return Lp
    se = s * np.sqrt((1.0 - phi ** 2) ** 3 / (1.0 + phi ** 2))
    g0, g1 = s * s, s * s * 2.0 * phi / (1.0 + phi ** 2)
    Lp[:2, :2] = np.linalg.inv(np.linalg.cholesky(np.array([[g0, g1], [g1, g0]])))
    i = np.arange(2, N)
    Lp[i, i] = 1.0 / se
    Lp[i, i - 1] = -2.0 * phi / se
    Lp[i, i - 2] = phi * phi / se
    return Lp


def fit(d, mn=0.5, ell=10.0, sig_p=SIG_P, kind="matern32"):
    x = d.x_uplift_coord_order
    lo, hi = float(x.min()), float(x.max())
    nodes = np.arange(0.0, XEND + 0.5 * H, H)
    N = nodes.size
    M = operator(d, mn, nodes)
    y = d.Zobs_order - d.Zobs_order[0]
    sw = np.sqrt(d.w_node)
    P0 = pattern(d, mn, lam=1.0)                          # first fit: noise level and reference level
    ref0 = (P0["nodes"] >= lo) & (P0["nodes"] <= lo + REF)
    kref = float(np.average(P0["g"][ref0]))
    Lc = resid_corr_length(d, P0)
    n_eff = max(float(d.s_km_model[-1] - d.s_km_model[0]) / (2.0 * Lc), 5.0)
    sig_d = P0["rmse"] * np.sqrt(y.size / n_eff)
    c = ((nodes >= lo) & (nodes <= lo + REF)).astype(float)
    c /= c.sum()
    Pm = np.eye(N) - np.outer(np.ones(N), c)                # k - k_ref, with k_ref = c . k
    Ad, bd = M * (sw / sig_d)[:, None], y * sw / sig_d
    for _ in range(4):                                      # the prior scale depends on k_ref
        Lp = prior_rows(N, H, ell, sig_p * kref, kind)
        A = np.vstack([Ad, Lp @ Pm])
        k, *_ = np.linalg.lstsq(A, np.r_[bd, np.zeros(N)], rcond=None)
        kref = float(c @ k)
    Ck = np.linalg.inv(A.T @ A)
    J = np.eye(N) / kref - np.outer(k, c) / kref ** 2       # r = k / (c . k)
    Cr = J @ Ck @ J.T
    zp = d.Zobs_order[0] + M @ k
    return dict(nodes=nodes, r=k / kref, r_sd=np.sqrt(np.clip(np.diag(Cr), 0.0, None)), kref=kref, z_pred=zp,
                rmse=float(np.sqrt(np.mean((d.Zobs_order - zp) ** 2))), lo=lo, hi=hi, sig_d=float(sig_d),
                Lc=Lc, n_eff=n_eff)


def fault(nodes, r, a0, n, dx=0.05, xmax=XPLOT):
    xs = np.arange(0.0, xmax + 0.5 * dx, dx)
    rr = np.clip(np.interp(xs, nodes, r), 0.0, None)
    sa = np.sin(np.radians(a0)) * rr ** n
    ok_sin = bool(sa.max() < 1.0)
    sc = np.clip(sa, 0.0, 0.999)
    T = np.concatenate(([0.0], np.cumsum(0.5 * (sc[1:] + sc[:-1]) * np.diff(xs))))
    xf, zf = xs - T * sc, -T * np.sqrt(1.0 - sc ** 2)
    ok_cross = bool(np.all(np.diff(xf) > 0))
    return dict(xs=xs, sa=sa, xf=xf, zf=zf, ok=ok_sin and ok_cross, ok_sin=ok_sin, ok_cross=ok_cross)


def table_row(R, theta0=THETA0, n=N_EXP, xmax=XPLOT):
    """The columns of Table 1 of the paper for one river: ramp = where the dip under the bedrock reach exceeds half the
    way from theta0 to its peak (in fault x; two stretches are joined), the peak dip with its 1-sigma range from the
    1-sigma range of k / k_ref, and the depth of the fault at x = 200 km.  As compute_table1_and_arc_stats of the
    paper's figure code (fig2_recommended_joint_4panel.py)."""
    F = fault(R["nodes"], R["r"], theta0, n, xmax=xmax)
    s0 = np.sin(np.radians(theta0))
    under = (F["xs"] >= R["lo"]) & (F["xs"] <= R["hi"])
    xs_u, xf_u = F["xs"][under], F["xf"][under]
    dip_u = np.degrees(np.arcsin(np.clip(F["sa"][under], 0.0, 1.0)))
    r_lo = np.clip(np.interp(xs_u, R["nodes"], R["r"] - R["r_sd"]), 0.0, None)
    r_hi = np.interp(xs_u, R["nodes"], R["r"] + R["r_sd"])
    dip_lo = np.degrees(np.arcsin(np.clip(s0 * (r_lo ** n), 0.0, 1.0)))
    dip_hi = np.degrees(np.arcsin(np.clip(s0 * (r_hi ** n), 0.0, 1.0)))
    ip = int(np.argmax(dip_u))
    in_r = dip_u >= 0.5 * (theta0 + dip_u[ip])
    lo, hi = float(xf_u[in_r].min()), float(xf_u[in_r].max())
    return dict(reach_lo_km=R["lo"], reach_hi_km=R["hi"], rmse_m=R["rmse"], ramp_mid_km=0.5 * (lo + hi),
                ramp_lo_km=lo, ramp_hi_km=hi, peak_dip_deg=float(dip_u[ip]), peak_dip_lo_deg=float(dip_lo[ip]),
                peak_dip_hi_deg=float(dip_hi[ip]), depth_200_km=float(-np.interp(200.0, F["xf"], F["zf"])))
