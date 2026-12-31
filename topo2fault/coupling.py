"""Interseismic coupling fitted jointly to horizontal and vertical geodetic rates on a given fault (Section 2.4).

Coupling is 1 from the MFT to a transition zone across which it falls to 0 (Wang et al., 2003, Eq. 1, shape factor 0.5;
xi_05 = along-dip position of coupling 0.5, W = full width).  On a grid of (xi_05, W), the slip rate (prior 18 +- 2.5
mm/yr) and an offset per vertical dataset are solved by linear least squares, the InSAR rates weighted by their
spatially correlated noise.  solve_gls_grid returns the best node and posterior quantiles; solve_gls_with_bands adds
the 68 % bands of the interseismic velocities.

Copied unchanged from the code used for the paper (figS3_all15_recommended_joint_4panel.py and
fig2_recommended_joint_4panel.py).
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import cycle as vk

S_PRIOR_MEAN = 18.0
S_PRIOR_SD = 2.5
S_LO, S_HI = 10.0, 26.0
XI05_LO, XI05_HI = 45.0, 185.0
W_LO, W_HI = 10.0, 130.0
XI_UPDIP_MIN = 15.0
GAMMA_WANG = 0.5
U05_WANG = float(-GAMMA_WANG * np.log(0.5 * (1.0 + np.exp(-1.0 / GAMMA_WANG))))   # 0.2836


def coupling_wang2003(l, xi_05, W):
    u = np.clip((np.asarray(l, dtype=float) - (xi_05 - U05_WANG * W)) / W, 0.0, 1.0)
    return (np.exp(-u / GAMMA_WANG) - np.exp(-1.0 / GAMMA_WANG)) / (1.0 - np.exp(-1.0 / GAMMA_WANG))


def transition_ok(xi_05, W, l_max):
    l0 = xi_05 - U05_WANG * W
    return (l0 >= XI_UPDIP_MIN - 1e-9) and (l0 + W <= l_max)


def solve_gls_grid(geod: dict, xk: np.ndarray, zk: np.ndarray, a_rad: np.ndarray, use_vertical: bool = True):
    """Standard Separable Generalized Least Squares (GLS) over 2-D grid (xi_05, W):
    At each (xi_05, W), linear parameters (s_slip, c0_gnss, c0_cont) are solved
    analytically in closed form!"""
    lk = vk.arc_length(xk, zk)
    l_seg_mid = np.append(0.5 * (lk[:-1] + lk[1:]), lk[-1])
    l_bend = lk[1:]
    l_max = float(lk[-1])

    op_h = vk.PrecomputedFaultOperators(geod["xh"], xk, zk, a_rad)
    inv_sh2 = 1.0 / (geod["sh_eff"] ** 2)

    has_vg = use_vertical and (geod["xvg"].size >= 2)  # need >=2 stations to constrain datum c0_gnss + slope!
    has_c = use_vertical and (geod["xc"].size >= 3)

    if geod["xvg"].size > 0:
        op_vg = vk.PrecomputedFaultOperators(geod["xvg"], xk, zk, a_rad)
        inv_svg2 = 1.0 / (geod["svg_eff"] ** 2)
        w_vg_sum = float(np.sum(inv_svg2))
        yg_bar = float(np.dot(inv_svg2, geod["vzg"])) / w_vg_sum
        yg_p = geod["vzg"] - yg_bar
    else:
        op_vg = None

    if has_c:
        op_c = vk.PrecomputedFaultOperators(geod["xc"], xk, zk, a_rad)
        cho_c = cho_factor(geod["cov_c"], lower=True, check_finite=False)
        ones_c = np.ones_like(geod["vzc"])
        Cinv_1 = cho_solve(cho_c, ones_c, check_finite=False)
        one_Cinv_1 = float(np.dot(ones_c, Cinv_1))
        one_Cinv_y = float(np.dot(geod["vzc"], Cinv_1))
        yc_p = geod["vzc"] - (one_Cinv_y / one_Cinv_1) * ones_c
    else:
        op_c = None

    xi_grid = np.linspace(XI05_LO, XI05_HI, 95)
    w_grid = np.linspace(W_LO, W_HI, 81)
    chi2_grid = np.full((xi_grid.size, w_grid.size), np.inf)
    s_grid = np.zeros_like(chi2_grid)
    c0g_grid = np.zeros_like(chi2_grid)
    c0c_grid = np.zeros_like(chi2_grid)

    A_prior = 1.0 / (S_PRIOR_SD ** 2)
    B_prior = S_PRIOR_MEAN / (S_PRIOR_SD ** 2)

    for i, xi in enumerate(xi_grid):
        for j, W in enumerate(w_grid):
            if not transition_ok(float(xi), float(W), l_max):
                continue
            cf = coupling_wang2003(l_seg_mid, float(xi), float(W))
            ca = coupling_wang2003(l_bend, float(xi), float(W))

            uh = op_h.predict(cf, ca, s_slip=1.0)["vh_inter"]
            A = float(np.dot(uh * uh, inv_sh2)) + A_prior
            B = float(np.dot(geod["vh"] * uh, inv_sh2)) + B_prior

            if has_vg:
                ug = op_vg.predict(cf, ca, s_slip=1.0)["vz_inter"]
                ug_bar = float(np.dot(inv_svg2, ug)) / w_vg_sum
                ug_p = ug - ug_bar
                A += float(np.dot(inv_svg2, ug_p * ug_p))
                B += float(np.dot(inv_svg2, yg_p * ug_p))

            if has_c:
                uc = op_c.predict(cf, ca, s_slip=1.0)["vz_inter"]
                Cinv_uc = cho_solve(cho_c, uc, check_finite=False)
                one_Cinv_uc = float(np.dot(ones_c, Cinv_uc))
                Cinv_uc_p = Cinv_uc - (one_Cinv_uc / one_Cinv_1) * Cinv_1
                uc_p = uc - (one_Cinv_uc / one_Cinv_1) * ones_c
                A += float(np.dot(uc_p, Cinv_uc_p))
                B += float(np.dot(yc_p, Cinv_uc_p))

            s_opt = float(np.clip(B / A, S_LO, S_HI))
            rh = geod["vh"] - s_opt * uh
            chi2 = float(np.dot(rh * rh, inv_sh2)) + ((s_opt - S_PRIOR_MEAN) / S_PRIOR_SD) ** 2

            c0_g = 0.0
            if has_vg:
                c0_g = float(yg_bar - s_opt * ug_bar)
                rg = geod["vzg"] - (s_opt * ug + c0_g)
                chi2 += float(np.dot(rg * rg, inv_svg2))
            elif geod["xvg"].size == 1:
                # Single station cannot constrain both datum and rate; reference datum to model for display only
                ug1 = op_vg.predict(cf, ca, s_slip=1.0)["vz_inter"]
                c0_g = float(geod["vzg"][0] - s_opt * ug1[0])

            c0_c = 0.0
            if has_c:
                c0_c = float((one_Cinv_y - s_opt * one_Cinv_uc) / one_Cinv_1)
                rc = geod["vzc"] - (s_opt * uc + c0_c)
                chi2 += float(np.dot(rc, cho_solve(cho_c, rc, check_finite=False)))

            chi2_grid[i, j] = chi2
            s_grid[i, j] = s_opt
            c0g_grid[i, j] = c0_g
            c0c_grid[i, j] = c0_c

    min_chi2 = float(np.min(chi2_grid))
    weights = np.exp(-0.5 * (chi2_grid - min_chi2))
    weights /= np.sum(weights)
    flat_w = weights.ravel()

    XI, WW = np.meshgrid(xi_grid, w_grid, indexing="ij")
    XC = np.interp(XI, lk, xk)

    def wq(arr):
        v = arr.ravel()
        o = np.argsort(v)
        cdf = np.cumsum(flat_w[o])
        return np.interp([0.16, 0.50, 0.84], cdf, v[o])

    imap = np.unravel_index(int(np.argmin(chi2_grid)), chi2_grid.shape)
    xi_b, w_b = float(xi_grid[imap[0]]), float(w_grid[imap[1]])
    s_b = float(s_grid[imap])
    c0g_b = float(c0g_grid[imap])
    c0c_b = float(c0c_grid[imap])

    cf_b = coupling_wang2003(l_seg_mid, xi_b, w_b)
    ca_b = coupling_wang2003(l_bend, xi_b, w_b)

    rms_h = float(np.sqrt(np.mean((geod["vh"] - op_h.predict(cf_b, ca_b, s_slip=s_b)["vh_inter"]) ** 2)))
    rms_vg = float(np.sqrt(np.mean((geod["vzg"] - (op_vg.predict(cf_b, ca_b, s_slip=s_b)["vz_inter"] + c0g_b)) ** 2))) if has_vg else np.nan
    rms_vc = float(np.sqrt(np.mean((geod["vzc"] - (op_c.predict(cf_b, ca_b, s_slip=s_b)["vz_inter"] + c0c_b)) ** 2))) if has_c else np.nan

    xg = np.linspace(0.1, 199.9, 300)
    op_grid = vk.PrecomputedFaultOperators(xg, xk, zk, a_rad)
    pr_grid = op_grid.predict(cf_b, ca_b, s_slip=s_b)

    return dict(
        xi_q=wq(XI),
        xc05_q=wq(XC),
        W_q=wq(WW),
        s_q=wq(s_grid),
        xi_map=xi_b,
        W_map=w_b,
        s_map=s_b,
        c0g_map=c0g_b,
        c0c_map=c0c_b,
        rms_h=rms_h,
        rms_vg=rms_vg,
        rms_vc=rms_vc,
        has_vg=has_vg,
        has_c=has_c,
        cf_map=cf_b,
        xg=xg,
        pr_grid=pr_grid,
    )


def solve_gls_with_bands(geod: dict, xk: np.ndarray, zk: np.ndarray, a_rad: np.ndarray):
    """Run solve_gls_grid and draw 250 posterior grid samples for 68% credible bands."""
    fj = solve_gls_grid(geod, xk, zk, a_rad, use_vertical=True)

    # Recompute exact 2D posterior weights on (xi, W) for credible bands
    from scipy.linalg import cho_factor, cho_solve
    lk = vk.arc_length(xk, zk)
    l_seg_mid = np.append(0.5 * (lk[:-1] + lk[1:]), lk[-1])
    l_bend = lk[1:]
    l_max = float(lk[-1])

    op_h = vk.PrecomputedFaultOperators(geod["xh"], xk, zk, a_rad)
    inv_sh2 = 1.0 / (geod["sh_eff"] ** 2)
    has_vg = geod["xvg"].size >= 2
    has_c = geod["xc"].size >= 3

    if has_vg:
        op_vg = vk.PrecomputedFaultOperators(geod["xvg"], xk, zk, a_rad)
        inv_svg2 = 1.0 / (geod["svg_eff"] ** 2)
        w_vg_sum = float(np.sum(inv_svg2))
        yg_bar = float(np.dot(inv_svg2, geod["vzg"])) / w_vg_sum
        yg_p = geod["vzg"] - yg_bar
    if has_c:
        op_c = vk.PrecomputedFaultOperators(geod["xc"], xk, zk, a_rad)
        cho_c = cho_factor(geod["cov_c"], lower=True, check_finite=False)
        ones_c = np.ones_like(geod["vzc"])
        Cinv_1 = cho_solve(cho_c, ones_c, check_finite=False)
        one_Cinv_1 = float(np.dot(ones_c, Cinv_1))
        one_Cinv_y = float(np.dot(geod["vzc"], Cinv_1))
        yc_p = geod["vzc"] - (one_Cinv_y / one_Cinv_1) * ones_c

    xi_grid = np.linspace(XI05_LO, XI05_HI, 95)
    w_grid = np.linspace(W_LO, W_HI, 81)
    chi2_grid = np.full((xi_grid.size, w_grid.size), np.inf)
    s_grid = np.zeros_like(chi2_grid)
    A_prior = 1.0 / (S_PRIOR_SD ** 2)
    B_prior = S_PRIOR_MEAN / (S_PRIOR_SD ** 2)

    for i, xi in enumerate(xi_grid):
        for j, W in enumerate(w_grid):
            if not transition_ok(float(xi), float(W), l_max):     # Wang et al. 2003 transition (2026-12-25)
                continue
            cf = coupling_wang2003(l_seg_mid, float(xi), float(W))
            ca = coupling_wang2003(l_bend, float(xi), float(W))
            uh = op_h.predict(cf, ca, s_slip=1.0)["vh_inter"]
            A = float(np.dot(uh * uh, inv_sh2)) + A_prior
            B = float(np.dot(geod["vh"] * uh, inv_sh2)) + B_prior
            if has_vg:
                ug = op_vg.predict(cf, ca, s_slip=1.0)["vz_inter"]
                ug_bar = float(np.dot(inv_svg2, ug)) / w_vg_sum
                ug_p = ug - ug_bar
                A += float(np.dot(inv_svg2, ug_p * ug_p))
                B += float(np.dot(inv_svg2, yg_p * ug_p))
            if has_c:
                uc = op_c.predict(cf, ca, s_slip=1.0)["vz_inter"]
                Cinv_uc = cho_solve(cho_c, uc, check_finite=False)
                one_Cinv_uc = float(np.dot(ones_c, Cinv_uc))
                Cinv_uc_p = Cinv_uc - (one_Cinv_uc / one_Cinv_1) * Cinv_1
                uc_p = uc - (one_Cinv_uc / one_Cinv_1) * ones_c
                A += float(np.dot(uc_p, Cinv_uc_p))
                B += float(np.dot(yc_p, Cinv_uc_p))
            s_opt = float(np.clip(B / A, S_LO, S_HI))
            rh = geod["vh"] - s_opt * uh
            chi2 = float(np.dot(rh * rh, inv_sh2)) + ((s_opt - S_PRIOR_MEAN) / S_PRIOR_SD) ** 2
            if has_vg:
                c0_g = float(yg_bar - s_opt * ug_bar)
                rg = geod["vzg"] - (s_opt * ug + c0_g)
                chi2 += float(np.dot(rg * rg, inv_svg2))
            if has_c:
                c0_c = float((one_Cinv_y - s_opt * one_Cinv_uc) / one_Cinv_1)
                rc = geod["vzc"] - (s_opt * uc + c0_c)
                chi2 += float(np.dot(rc, cho_solve(cho_c, rc, check_finite=False)))
            chi2_grid[i, j] = chi2
            s_grid[i, j] = s_opt

    weights = np.exp(-0.5 * (chi2_grid - float(np.min(chi2_grid))))
    weights /= np.sum(weights)
    flat_w = weights.ravel()

    xg = fj["xg"]
    op_grid = vk.PrecomputedFaultOperators(xg, xk, zk, a_rad)
    rng = np.random.default_rng(20261215 + geod["rid"])
    draws = rng.choice(flat_w.size, size=250, replace=True, p=flat_w)
    vh_d, vz_d = [], []
    for idx in draws:
        ii, jj = np.unravel_index(int(idx), chi2_grid.shape)
        cf = coupling_wang2003(l_seg_mid, float(xi_grid[ii]), float(w_grid[jj]))
        ca = coupling_wang2003(l_bend, float(xi_grid[ii]), float(w_grid[jj]))
        pr = op_grid.predict(cf, ca, s_slip=float(s_grid[ii, jj]))
        vh_d.append(pr["vh_inter"])
        vz_d.append(pr["vz_inter"])
    fj["vh_q"] = np.percentile(np.asarray(vh_d), [16, 50, 84], axis=0)
    fj["vz_q"] = np.percentile(np.asarray(vz_d), [16, 50, 84], axis=0)
    return fj
