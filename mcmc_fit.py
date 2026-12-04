import time
import multiprocessing as mp
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq, minimize
import emcee
import corner

C_LIGHT = 299792.458
LAM_TH = np.sqrt(2.0 / 3.0)
OMB_H2 = 0.02236
DE_S8_FACTOR = 0.8044 / 0.8114  # ratio of w0=-0.930,wa=-0.117 to LCDM at fixed As

# Load exact CAMB Boltzmann 2D sigma8(omh2, f_light) table at fixed As = 2.1e-9
_CAMB_TAB = np.load("/Users/anshveerbindra/Documents/Relational Cosmology/camb_suppression_table.npz")
_F_GRID = _CAMB_TAB["f_grid"]
_OMH2_GRID = _CAMB_TAB["omh2_grid"]
_S8_MAT = _CAMB_TAB["s8_mat"] / DE_S8_FACTOR
_DNEFF_GRID = _CAMB_TAB["dneff_grid"]
_S8_INTERP = RegularGridInterpolator((_OMH2_GRID, _F_GRID), _S8_MAT, bounds_error=False, fill_value=None)

# Chen, Huang & Wang (2019, JCAP 02, 028) Planck 2018 TT,TE,EE+lowE distance priors: {R, l_A, ombh2}
CMB_MEAN = np.array([1.7502, 301.47, 0.02236])
CMB_ICOV = np.array([
    [94392.3971, -1360.4913, 1664517.2916],
    [-1360.4913, 161.4349, 3671.6180],
    [1664517.2916, 3671.6180, 79719182.5162],
])

# DESI 2024 VI (arXiv:2404.03002, Table 1) with D_M-D_H correlations r
DESI_ISO_DATA = [(0.295, 7.93, 0.15)]
DESI_ANISO_DATA = [
    (0.510, 13.62, 0.25, 20.98, 0.61, -0.445),
    (0.706, 16.85, 0.32, 20.08, 0.60, -0.420),
    (0.930, 21.71, 0.28, 17.88, 0.35, -0.389),
    (1.317, 27.79, 0.69, 13.82, 0.42, -0.444),
    (2.330, 39.71, 0.94, 8.52, 0.17, -0.477),
]

# BOSS/eBOSS DR16 RSD f*sigma8 (Alam et al. 2021)
RSD_FS8_DATA = [
    (0.38, 0.497, 0.045),
    (0.51, 0.459, 0.038),
    (0.698, 0.473, 0.044),
    (0.85, 0.315, 0.095),
    (1.480, 0.462, 0.045),
]

# DES Y3 3x2pt weak-lensing S8 (Abbott et al. 2022)
S8_DES_Y3 = (0.776, 0.017)


def light_sector_effects(f_light, omh2=0.1430):
    f_clamped = float(np.clip(f_light, 0.0, 0.14))
    dneff = 0.5 * f_clamped if f_clamped > 1e-6 else 0.0
    s8_camb = float(_S8_INTERP([[omh2, f_clamped]])[0])
    return dneff, s8_camb


def omega_rad(H0, delta_neff):
    h = H0 / 100.0
    og0 = 2.469e-5 / (h ** 2)
    return og0, og0 * (1.0 + (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0) * (3.044 + delta_neff))


def z_star_hu_sugiyama(obh2, omh2):
    g1 = 0.0783 * (obh2 ** -0.238) / (1.0 + 39.5 * (obh2 ** 0.763))
    g2 = 0.560 / (1.0 + 21.1 * (obh2 ** 1.81))
    return 1048.0 * (1.0 + 0.00124 * (obh2 ** -0.738)) * (1.0 + g1 * (omh2 ** g2))


def rs_exact(z_lim, H0, omega_m0, delta_neff):
    h = H0 / 100.0
    ob0 = OMB_H2 / (h ** 2)
    og0, or0 = omega_rad(H0, delta_neff)
    zg = np.geomspace(z_lim, 1e6, 700)
    E_e = np.sqrt(omega_m0 * (1.0 + zg) ** 3 + or0 * (1.0 + zg) ** 4)
    Rb = 3.0 * ob0 / (4.0 * og0 * (1.0 + zg))
    cs = C_LIGHT / np.sqrt(3.0 * (1.0 + Rb))
    return float(np.trapezoid(cs / (H0 * E_e), zg))


def solve_theory(lam, phi_init, f_light, omega_m0, H0):
    omh2 = omega_m0 * (H0 / 100.0) ** 2
    delta_neff, s8_camb = light_sector_effects(f_light, omh2)
    _, omega_r0 = omega_rad(H0, delta_neff)

    def V_rel(phi, V0):
        return V0 * (1.0 - np.exp(-lam * phi)) ** 2

    def dV_dphi(phi, V0):
        e = np.exp(-lam * phi)
        return 2.0 * V0 * lam * e * (1.0 - e)

    def integrate_bg(V0, N_eval):
        def ode(N, y):
            phi, dphi = y
            rm = omega_m0 * np.exp(-3.0 * N)
            rr = omega_r0 * np.exp(-4.0 * N)
            denom = max(1.0 - dphi ** 2 / 6.0, 0.05)
            E2 = (rm + rr + V_rel(phi, V0)) / denom
            de_e = -1.5 * (rm + (4.0 / 3.0) * rr + E2 * dphi ** 2 / 3.0) / E2
            ddphi = -(3.0 + de_e) * dphi - (3.0 / E2) * dV_dphi(phi, V0)
            return [dphi, ddphi]

        return solve_ivp(ode, [N_eval[0], N_eval[-1]], [phi_init, 0.0], t_eval=N_eval, rtol=1e-4, atol=1e-6)

    N_bg = np.linspace(-7.05, 0.0, 160)
    V0_guess = (1.0 - omega_m0) / max((1.0 - np.exp(-lam * phi_init)) ** 2, 1e-6)

    def res_fn(V0):
        sol = integrate_bg(V0, N_bg)
        if not sol.success:
            return 1e3
        phi0, dphi0 = sol.y[0, -1], sol.y[1, -1]
        E2 = (omega_m0 + omega_r0 + V_rel(phi0, V0)) / max(1.0 - dphi0 ** 2 / 6.0, 0.05)
        return E2 - 1.0

    V0_opt = brentq(res_fn, 0.2 * V0_guess, 5.0 * V0_guess, xtol=1e-4)
    sol_bg = integrate_bg(V0_opt, N_bg)
    phi, dphi = sol_bg.y[0], sol_bg.y[1]
    E = np.sqrt((omega_m0 * np.exp(-3.0 * N_bg) + omega_r0 * np.exp(-4.0 * N_bg) + V_rel(phi, V0_opt)) / (1.0 - dphi ** 2 / 6.0))
    z_bg = np.exp(-N_bg) - 1.0

    mask = N_bg >= -4.6
    N_p = N_bg[mask]

    def growth_ode(N_val, y):
        d, dd = y
        ph = np.interp(N_val, N_bg, phi)
        dph = np.interp(N_val, N_bg, dphi)
        rm = omega_m0 * np.exp(-3.0 * N_val)
        rr_v = omega_r0 * np.exp(-4.0 * N_val)
        e2 = (rm + rr_v + V_rel(ph, V0_opt)) / (1.0 - dph ** 2 / 6.0)
        de_e = -1.5 * (rm + (4.0 / 3.0) * rr_v + e2 * dph ** 2 / 3.0) / e2
        return [dd, -(2.0 + de_e) * dd + (1.5 / e2) * rm * d]

    a_init = np.exp(N_p[0])
    sol_g = solve_ivp(growth_ode, [N_p[0], 0.0], [a_init, a_init], t_eval=N_p, rtol=1e-4, atol=1e-6)
    delta_m = sol_g.y[0]
    f_growth = sol_g.y[1] / delta_m

    # Reference LCDM growth factor at same (omega_m0, H0) for DE growth-ratio modulation
    omega_L0 = 1.0 - omega_m0 - omega_r0
    def lcdm_g_ode(N_val, y):
        d, dd = y
        rm = omega_m0 * np.exp(-3.0 * N_val)
        rr_v = omega_r0 * np.exp(-4.0 * N_val)
        e2 = rm + rr_v + omega_L0
        de_e = -1.5 * (rm + (4.0 / 3.0) * rr_v) / e2
        return [dd, -(2.0 + de_e) * dd + (1.5 / e2) * rm * d]
    sol_gl = solve_ivp(lcdm_g_ode, [N_p[0], 0.0], [a_init, a_init], t_eval=N_p, rtol=1e-4, atol=1e-6)
    de_growth_ratio = delta_m[-1] / sol_gl.y[0, -1]

    sigma8_0 = s8_camb * de_growth_ratio
    sigma8_z = (delta_m / delta_m[-1]) * sigma8_0
    fsigma8 = f_growth * sigma8_z
    S8_0 = sigma8_0 * np.sqrt(omega_m0 / 0.3)

    return z_bg[::-1], E[::-1], (np.exp(-N_p) - 1.0)[::-1], fsigma8[::-1], S8_0


def solve_lcdm_params(omega_m0, H0):
    omh2 = omega_m0 * (H0 / 100.0) ** 2
    _, s8_camb = light_sector_effects(0.0, omh2)
    _, omega_r0 = omega_rad(H0, 0.0)
    omega_L0 = 1.0 - omega_m0 - omega_r0
    N_bg = np.linspace(-7.05, 0.0, 160)
    E = np.sqrt(omega_m0 * np.exp(-3.0 * N_bg) + omega_r0 * np.exp(-4.0 * N_bg) + omega_L0)
    N_p = N_bg[N_bg >= -4.6]

    def growth_ode(N_val, y):
        d, dd = y
        rm = omega_m0 * np.exp(-3.0 * N_val)
        rr = omega_r0 * np.exp(-4.0 * N_val)
        e2 = rm + rr + omega_L0
        de_e = -1.5 * (rm + (4.0 / 3.0) * rr) / e2
        return [dd, -(2.0 + de_e) * dd + (1.5 / e2) * rm * d]

    a_init = np.exp(N_p[0])
    sol_g = solve_ivp(growth_ode, [N_p[0], 0.0], [a_init, a_init], t_eval=N_p, rtol=1e-4, atol=1e-6)
    delta_m = sol_g.y[0]
    f_growth = sol_g.y[1] / delta_m
    sigma8_z = (delta_m / delta_m[-1]) * s8_camb
    fsigma8 = f_growth * sigma8_z
    S8_0 = s8_camb * np.sqrt(omega_m0 / 0.3)
    return (np.exp(-N_bg) - 1.0)[::-1], E[::-1], (np.exp(-N_p) - 1.0)[::-1], fsigma8[::-1], S8_0


def eval_chi2_parts(z_bg, E_bg, z_p, fs8_p, S8_0, H0, omega_m0, delta_neff, s8_obs=S8_DES_Y3):
    h = H0 / 100.0
    omh2 = omega_m0 * (h ** 2)
    b1 = 0.313 * (omh2 ** -0.419) * (1.0 + 0.607 * (omh2 ** 0.674))
    b2 = 0.238 * (omh2 ** 0.223)
    zd = 1291.0 * (omh2 ** 0.251) / (1.0 + 0.659 * (omh2 ** 0.828)) * (1.0 + b1 * (OMB_H2 ** b2))
    r_d = rs_exact(zd, H0, omega_m0, delta_neff)

    dm_grid = (C_LIGHT / H0) * cumulative_trapezoid(1.0 / E_bg, z_bg, initial=0.0)
    dh_grid = (C_LIGHT / H0) / E_bg

    chi2_bao = 0.0
    for z_eff, val, sig in DESI_ISO_DATA:
        dm, dh = np.interp(z_eff, z_bg, dm_grid), np.interp(z_eff, z_bg, dh_grid)
        dv = (z_eff * dm ** 2 * dh) ** (1.0 / 3.0)
        chi2_bao += ((dv / r_d - val) / sig) ** 2

    for z_eff, val_m, sig_m, val_h, sig_h, r in DESI_ANISO_DATA:
        dm = np.interp(z_eff, z_bg, dm_grid) / r_d
        dh = np.interp(z_eff, z_bg, dh_grid) / r_d
        u_m = (dm - val_m) / sig_m
        u_h = (dh - val_h) / sig_h
        chi2_bao += (u_m ** 2 + u_h ** 2 - 2.0 * r * u_m * u_h) / (1.0 - r ** 2)

    chi2_rsd = 0.0
    for z_eff, val, sig in RSD_FS8_DATA:
        chi2_rsd += ((np.interp(z_eff, z_p, fs8_p) - val) / sig) ** 2

    chi2_s8 = ((S8_0 - s8_obs[0]) / s8_obs[1]) ** 2 if s8_obs is not None else 0.0

    # Planck 2018 (R, l_A, ombh2) distance priors
    zs = z_star_hu_sugiyama(OMB_H2, omh2)
    rs = rs_exact(zs, H0, omega_m0, delta_neff)
    z_hi = np.geomspace(1e-4, zs, 800)
    dm_s = (C_LIGHT / H0) * np.trapezoid(1.0 / np.interp(z_hi, z_bg, E_bg), z_hi)
    R = np.sqrt(omega_m0) * (H0 / C_LIGHT) * dm_s
    lA = np.pi * dm_s / rs
    dv = np.array([R, lA, OMB_H2]) - CMB_MEAN
    chi2_cmb = float(dv @ CMB_ICOV @ dv)
    total = chi2_cmb + chi2_bao + chi2_rsd + chi2_s8
    return chi2_cmb, chi2_bao, chi2_rsd, chi2_s8, total


def eval_chi2(z_bg, E_bg, z_p, fs8_p, S8_0, H0, omega_m0, delta_neff, s8_obs=S8_DES_Y3):
    return eval_chi2_parts(z_bg, E_bg, z_p, fs8_p, S8_0, H0, omega_m0, delta_neff, s8_obs)[4]


def log_prior(theta):
    phi_init, f_light, omega_m0, H0 = theta
    if not (1.4 <= phi_init <= 4.0 and 0.0 <= f_light <= 0.14 and 0.25 <= omega_m0 <= 0.38 and 64.0 <= H0 <= 72.0):
        return -np.inf
    return 0.0


def log_likelihood(theta):
    phi_init, f_light, omega_m0, H0 = theta
    try:
        omh2 = omega_m0 * (H0 / 100.0) ** 2
        delta_neff, _ = light_sector_effects(f_light, omh2)
        z_bg, E_bg, z_p, fs8_p, S8_0 = solve_theory(LAM_TH, phi_init, f_light, omega_m0, H0)
        return -0.5 * eval_chi2(z_bg, E_bg, z_p, fs8_p, S8_0, H0, omega_m0, delta_neff)
    except Exception:
        return -np.inf


def log_prob(theta):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta)


def log_prob_locked(theta):
    phi_init, omega_m0, H0 = theta
    if not (1.4 <= phi_init <= 4.0 and 0.25 <= omega_m0 <= 0.38 and 64.0 <= H0 <= 72.0):
        return -np.inf
    return log_likelihood([phi_init, 2.0 / 31.0, omega_m0, H0])


if __name__ == "__main__":
    t0 = time.time()

    def lcdm_chi2(p):
        om, h0 = p
        if not (0.25 <= om <= 0.38 and 64.0 <= h0 <= 72.0):
            return 1e9
        z_bg, E_bg, z_p, fs8_p, S8_0 = solve_lcdm_params(om, h0)
        return eval_chi2(z_bg, E_bg, z_p, fs8_p, S8_0, h0, om, 0.0)

    res_lcdm = minimize(lcdm_chi2, [0.313, 68.0], method="Nelder-Mead")
    chi2_lcdm = res_lcdm.fun
    om_lcdm, h0_lcdm = res_lcdm.x
    _, _, _, _, s8_lcdm = solve_lcdm_params(om_lcdm, h0_lcdm)
    print(f"Refitted LCDM (k=2, Planck R,lA + DESI + RSD + DES Y3): chi2={chi2_lcdm:.2f} at Omega_m0={om_lcdm:.4f}, H0={h0_lcdm:.2f}, S8={s8_lcdm:.4f}")

    ndim, nwalkers, nsteps, burn = 4, 24, 1500, 300
    rng = np.random.default_rng(42)
    p0 = np.column_stack([
        rng.uniform(2.0, 3.8, nwalkers),
        rng.uniform(0.03, 0.11, nwalkers),
        rng.normal(om_lcdm, 0.008, nwalkers),
        rng.normal(h0_lcdm, 0.3, nwalkers),
    ])

    with mp.Pool() as pool:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, pool=pool)
        sampler.run_mcmc(p0, nsteps, progress=False)

    tau = sampler.get_autocorr_time(quiet=True)
    samples = sampler.get_chain(discard=burn, flat=True)
    log_probs = sampler.get_log_prob(discard=burn, flat=True)
    chi2_min = -2.0 * np.max(log_probs)

    n_data = 20
    aic_lcdm = chi2_lcdm + 2 * 2
    aic_rel = chi2_min + 2 * 4
    bic_lcdm = chi2_lcdm + 2 * np.log(n_data)
    bic_rel = chi2_min + 4 * np.log(n_data)

    print(f"Planck+DESI+RSD+S8 Joint MCMC (k=4, 20 pts) in {time.time() - t0:.1f}s | chi2_min={chi2_min:.2f}")
    print(f"Delta chi2 = {chi2_min - chi2_lcdm:+.2f} | Delta AIC = {aic_rel - aic_lcdm:+.2f} | Delta BIC = {bic_rel - bic_lcdm:+.2f}")
    print(f"Autocorrelation times tau = {np.round(tau, 1)} | ESS ~ {int(samples.shape[0] / np.max(tau))}")
    for i, name in enumerate(["phi_init", "f_light", "Omega_m0", "H0"]):
        q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])
        q025, q975 = np.percentile(samples[:, i], [2.5, 97.5])
        print(f"  {name:12s}: {q50:7.4f} (+{q84-q50:.4f}/-{q50-q16:.4f}) [68%] | [{q025:.4f}, {q975:.4f}] [95%]")

    best_free = samples[np.argmax(log_probs)]
    z_bg_f, E_bg_f, z_pf, fs8_pf, s8_f = solve_theory(LAM_TH, best_free[0], best_free[1], best_free[2], best_free[3])
    dneff_f, _ = light_sector_effects(best_free[1], best_free[2] * (best_free[3] / 100.0) ** 2)
    parts_f = eval_chi2_parts(z_bg_f, E_bg_f, z_pf, fs8_pf, s8_f, best_free[3], best_free[2], dneff_f)

    z_bg_l0, E_bg_l0, z_pl0, fs8_pl0, s8_l0 = solve_lcdm_params(om_lcdm, h0_lcdm)
    parts_l0 = eval_chi2_parts(z_bg_l0, E_bg_l0, z_pl0, fs8_pl0, s8_l0, h0_lcdm, om_lcdm, 0.0)

    # 3D Locked-Cascade MCMC (k=3, f_light = 2/31 fixed by q=1/2 discrete benchmark)
    p0_l = np.column_stack([rng.uniform(2.0, 3.8, nwalkers), rng.normal(0.32, 0.006, nwalkers), rng.normal(67.8, 0.3, nwalkers)])
    with mp.Pool() as pool:
        samp_l = emcee.EnsembleSampler(nwalkers, 3, log_prob_locked, pool=pool)
        samp_l.run_mcmc(p0_l, nsteps, progress=False)
    tau_l = samp_l.get_autocorr_time(quiet=True)
    s_l = samp_l.get_chain(discard=burn, flat=True)
    lp_l = samp_l.get_log_prob(discard=burn, flat=True)
    chi2_l = -2.0 * np.max(lp_l)
    best_locked = s_l[np.argmax(lp_l)]
    z_bg_k, E_bg_k, z_pk, fs8_pk, s8_k = solve_theory(LAM_TH, best_locked[0], 2.0 / 31.0, best_locked[1], best_locked[2])
    dneff_k, _ = light_sector_effects(2.0 / 31.0, best_locked[1] * (best_locked[2] / 100.0) ** 2)
    parts_k = eval_chi2_parts(z_bg_k, E_bg_k, z_pk, fs8_pk, s8_k, best_locked[2], best_locked[1], dneff_k)

    print(f"\nLocked Cascade 3D MCMC (k=3, f_light=2/31=0.0645): chi2_min={chi2_l:.2f}")
    print(f"Delta chi2 = {chi2_l - chi2_lcdm:+.2f} | Delta AIC = {chi2_l - chi2_lcdm + 2:+.2f} | Delta BIC = {chi2_l - chi2_lcdm + np.log(n_data):+.2f}")
    print(f"tau = {np.round(tau_l, 1)} | ESS ~ {int(s_l.shape[0] / np.max(tau_l))}")
    for i, name in enumerate(["phi_init", "Omega_m0", "H0"]):
        q16, q50, q84 = np.percentile(s_l[:, i], [16, 50, 84])
        q025, q975 = np.percentile(s_l[:, i], [2.5, 97.5])
        print(f"  {name:12s}: {q50:7.4f} (+{q84-q50:.4f}/-{q50-q16:.4f}) [68%] | [{q025:.4f}, {q975:.4f}] [95%]")

    print("\n--- Per-Dataset chi2 Breakdown ---")
    print(f"  LCDM   (S8={s8_l0:.4f}): CMB={parts_l0[0]:.2f}, BAO={parts_l0[1]:.2f}, RSD={parts_l0[2]:.2f}, S8={parts_l0[3]:.2f}, Total={parts_l0[4]:.2f}")
    print(f"  Free   (S8={s8_f:.4f}): CMB={parts_f[0]:.2f}, BAO={parts_f[1]:.2f}, RSD={parts_f[2]:.2f}, S8={parts_f[3]:.2f}, Total={parts_f[4]:.2f}")
    print(f"  Locked (S8={s8_k:.4f}): CMB={parts_k[0]:.2f}, BAO={parts_k[1]:.2f}, RSD={parts_k[2]:.2f}, S8={parts_k[3]:.2f}, Total={parts_k[4]:.2f}")

    # Corner plot: 4D Free-f_light (blue) + 3D Locked-Cascade (orange, at f_light=2/31)
    fig = corner.corner(
        samples,
        labels=[r"$\phi_{\rm init}/M_{\rm Pl}$", r"$f_{\rm light}$", r"$\Omega_{m,0}$", r"$H_0$ [km/s/Mpc]"],
        color="tab:blue",
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_fmt=".3f",
        truths=[None, 2.0 / 31.0, om_lcdm, h0_lcdm],
    )
    # Overlay 3D locked-cascade samples on (phi_init, Omega_m0, H0) axes
    s_l_4d = np.column_stack([s_l[:, 0], np.full(len(s_l), 2.0 / 31.0) + rng.normal(0, 1e-4, len(s_l)), s_l[:, 1], s_l[:, 2]])
    axes = np.array(fig.axes).reshape((4, 4))
    for row in [2, 3]:
        for col in [0, 2, 3]:
            if row > col:
                corner.hist2d(s_l_4d[:, col], s_l_4d[:, row], ax=axes[row, col], color="tab:orange", plot_datapoints=False, plot_density=False)
    for idx_3d, ax_idx in [(0, 0), (1, 2), (2, 3)]:
        axes[ax_idx, ax_idx].hist(s_l[:, idx_3d], bins=25, density=True, histtype="step", color="tab:orange", lw=1.6)
    fig.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/mcmc_corner.png", dpi=180)

    # S8 Robustness Scan (profile likelihood over LCDM k=2 vs Locked k=3)
    print("\n--- S8 Dataset Robustness Scan (Locked k=3 vs LCDM k=2) ---")
    s8_cases = [
        ("DES Y3 (0.776 +- 0.017)", (0.776, 0.017), 20),
        ("DES Y3 + KiDS-1000 (0.790 +- 0.016)", (0.790, 0.016), 20),
        ("KiDS-Legacy (0.815 +- 0.018)", (0.815, 0.018), 20),
        ("No S8 prior (19 pts)", None, 19),
    ]
    for label, s8_obs, n_pts in s8_cases:
        def l_fn(p):
            om, h0 = p
            if not (0.25 <= om <= 0.38 and 64.0 <= h0 <= 72.0):
                return 1e9
            zb, eb, zp, fp, s8v = solve_lcdm_params(om, h0)
            return eval_chi2(zb, eb, zp, fp, s8v, h0, om, 0.0, s8_obs)
        def k_fn(p):
            ph, om, h0 = p
            if not (1.4 <= ph <= 4.0 and 0.25 <= om <= 0.38 and 64.0 <= h0 <= 72.0):
                return 1e9
            dn, _ = light_sector_effects(2.0 / 31.0, om * (h0 / 100.0) ** 2)
            zb, eb, zp, fp, s8v = solve_theory(LAM_TH, ph, 2.0 / 31.0, om, h0)
            return eval_chi2(zb, eb, zp, fp, s8v, h0, om, dn, s8_obs)
        r_l = minimize(l_fn, [0.313, 68.0], method="Nelder-Mead")
        r_k = minimize(k_fn, [3.0, 0.320, 67.7], method="Nelder-Mead")
        dc2 = r_k.fun - r_l.fun
        daic = dc2 + 2.0
        dbic = dc2 + np.log(n_pts)
        print(f"  {label:36s}: LCDM={r_l.fun:.2f}, Locked={r_k.fun:.2f}, dchi2={dc2:+.2f}, dAIC={daic:+.2f}, dBIC={dbic:+.2f}")
