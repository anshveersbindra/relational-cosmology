import time
import multiprocessing as mp
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import brentq, minimize
import emcee
import corner

from toy_model import OMEGA_B0, OMEGA_GAMMA0, omega_rad_total

SIGMA8_REF = 0.811
C_LIGHT = 299792.458
LAM_TH = np.sqrt(2.0 / 3.0)

# DESI 2024 VI (arXiv:2404.03002, Table 1) with D_M-D_H correlations r
DESI_ISO_DATA = [
    (0.295, 7.93, 0.15),  # BGS D_V/r_d
]

DESI_ANISO_DATA = [
    (0.510, 13.62, 0.25, 20.98, 0.61, -0.445),  # LRG1
    (0.706, 16.85, 0.32, 20.08, 0.60, -0.420),  # LRG2
    (0.930, 21.71, 0.28, 17.88, 0.35, -0.389),  # LRG3+ELG1
    (1.317, 27.79, 0.69, 13.82, 0.42, -0.444),  # ELG2
    (2.330, 39.71, 0.94, 8.52, 0.17, -0.477),   # Lya QSO
]

# BOSS/eBOSS DR16 RSD f*sigma8 (Alam et al. 2021)
RSD_FS8_DATA = [
    (0.38, 0.497, 0.045),
    (0.51, 0.459, 0.038),
    (0.698, 0.473, 0.044),
    (0.85, 0.315, 0.095),
    (1.480, 0.462, 0.045),
]


def compute_rd(H0, omega_m0, delta_neff):
    h = H0 / 100.0
    omega_b = OMEGA_B0 * h ** 2
    omega_m = omega_m0 * h ** 2
    b1 = 0.313 * (omega_m ** -0.419) * (1.0 + 0.607 * (omega_m ** 0.674))
    b2 = 0.238 * (omega_m ** 0.223)
    z_d = 1291.0 * (omega_m ** 0.251) / (1.0 + 0.659 * (omega_m ** 0.828)) * (1.0 + b1 * (omega_b ** b2))

    z_grid = np.geomspace(z_d, 1e5, 400)
    omega_r0 = omega_rad_total(delta_neff)
    E_early = np.sqrt(omega_m0 * (1.0 + z_grid) ** 3 + omega_r0 * (1.0 + z_grid) ** 4)
    R_b = (3.0 * OMEGA_B0) / (4.0 * OMEGA_GAMMA0 * (1.0 + z_grid))
    c_s = C_LIGHT / np.sqrt(3.0 * (1.0 + R_b))
    return float(np.trapezoid(c_s / (H0 * E_early), z_grid))


def solve_theory(lam, phi_init, beta, delta_neff, omega_m0, N_start=-7.0):
    omega_dm0 = omega_m0 - OMEGA_B0
    omega_r0 = omega_rad_total(delta_neff)

    def V_rel(phi, V0):
        return V0 * (1.0 - np.exp(-lam * phi)) ** 2

    def dV_dphi(phi, V0):
        e = np.exp(-lam * phi)
        return 2.0 * V0 * lam * e * (1.0 - e)

    def integrate_bg(V0, phi_ref, N_eval):
        def ode(N, y):
            phi, dphi = y
            ro = OMEGA_B0 * np.exp(-3.0 * N)
            rd = omega_dm0 * np.exp(-3.0 * N - beta * (phi - phi_ref))
            rr = omega_r0 * np.exp(-4.0 * N)
            denom = max(1.0 - dphi ** 2 / 6.0, 0.05)
            E2 = (ro + rd + rr + V_rel(phi, V0)) / denom
            de_e = -1.5 * (ro + rd + (4.0 / 3.0) * rr + E2 * dphi ** 2 / 3.0) / E2
            ddphi = -(3.0 + de_e) * dphi + (3.0 / E2) * (beta * rd - dV_dphi(phi, V0))
            return [dphi, ddphi]

        return solve_ivp(ode, [N_eval[0], N_eval[-1]], [phi_init, 0.0], t_eval=N_eval, rtol=1e-4, atol=1e-6)

    N_bg = np.linspace(N_start, 0.0, 140)
    phi_ref = phi_init
    V0_guess = (1.0 - omega_m0) / max((1.0 - np.exp(-lam * phi_init)) ** 2, 1e-6)
    n_passes = 2 if abs(beta) > 1e-5 else 1

    for _ in range(n_passes):
        def res_fn(V0):
            sol = integrate_bg(V0, phi_ref, N_bg)
            if not sol.success:
                return 1e3
            phi0, dphi0 = sol.y[0, -1], sol.y[1, -1]
            rd0 = omega_dm0 * np.exp(-beta * (phi0 - phi_ref))
            E2 = (OMEGA_B0 + rd0 + omega_r0 + V_rel(phi0, V0)) / max(1.0 - dphi0 ** 2 / 6.0, 0.05)
            return E2 - 1.0

        V0_opt = brentq(res_fn, 0.2 * V0_guess, 5.0 * V0_guess, xtol=1e-4)
        sol_bg = integrate_bg(V0_opt, phi_ref, N_bg)
        phi_ref = sol_bg.y[0, -1]

    phi, dphi = sol_bg.y[0], sol_bg.y[1]
    ro = OMEGA_B0 * np.exp(-3.0 * N_bg)
    rd = omega_dm0 * np.exp(-3.0 * N_bg - beta * (phi - phi_ref))
    rr = omega_r0 * np.exp(-4.0 * N_bg)
    E = np.sqrt((ro + rd + rr + V_rel(phi, V0_opt)) / (1.0 - dphi ** 2 / 6.0))
    z_bg = np.exp(-N_bg) - 1.0

    mask = N_bg >= -4.6
    N_p = N_bg[mask]

    def growth_ode(N_val, y):
        do, ddo, dd, ddd = y
        ph = np.interp(N_val, N_bg, phi)
        dph = np.interp(N_val, N_bg, dphi)
        ro_v = OMEGA_B0 * np.exp(-3.0 * N_val)
        rd_v = omega_dm0 * np.exp(-3.0 * N_val - beta * (ph - phi_ref))
        rr_v = omega_r0 * np.exp(-4.0 * N_val)
        e2 = (ro_v + rd_v + rr_v + V_rel(ph, V0_opt)) / (1.0 - dph ** 2 / 6.0)
        de_e = -1.5 * (ro_v + rd_v + (4.0 / 3.0) * rr_v + e2 * dph ** 2 / 3.0) / e2
        ddo2 = -(2.0 + de_e) * ddo + (1.5 / e2) * (ro_v * do + rd_v * dd)
        ddd2 = -(2.0 + de_e - beta * dph) * ddd + (1.5 / e2) * (ro_v * do + (1.0 + 2.0 * beta ** 2) * rd_v * dd)
        return [ddo, ddo2, ddd, ddd2]

    f_dm = omega_dm0 / omega_m0
    p_plus = 0.25 * (-1.0 + np.sqrt(1.0 + 24.0 * (1.0 + 2.0 * beta ** 2 * f_dm)))
    a_init = np.exp(N_p[0])
    y0 = [a_init, a_init, a_init ** p_plus, p_plus * (a_init ** p_plus)]
    sol_g = solve_ivp(growth_ode, [N_p[0], 0.0], y0, t_eval=N_p, rtol=1e-5, atol=1e-7)

    ro_p, rd_p = ro[mask], rd[mask]
    delta_m = (ro_p * sol_g.y[0] + rd_p * sol_g.y[2]) / (ro_p + rd_p)
    f_growth = np.gradient(delta_m, N_p) / delta_m
    fsigma8 = f_growth * (delta_m * (SIGMA8_REF / 0.7793))
    z_p = np.exp(-N_p) - 1.0

    return z_bg[::-1], E[::-1], z_p[::-1], fsigma8[::-1]


def solve_lcdm_params(omega_m0):
    omega_r0 = omega_rad_total(0.0)
    omega_L0 = 1.0 - omega_m0 - omega_r0
    N_bg = np.linspace(-7.0, 0.0, 140)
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
    sol_g = solve_ivp(growth_ode, [N_p[0], 0.0], [a_init, a_init], t_eval=N_p, rtol=1e-5, atol=1e-7)
    delta_m = sol_g.y[0]
    f_growth = sol_g.y[1] / delta_m
    fsigma8 = f_growth * (delta_m * (SIGMA8_REF / 0.7793))
    return (np.exp(-N_bg) - 1.0)[::-1], E[::-1], (np.exp(-N_p) - 1.0)[::-1], fsigma8[::-1]


def eval_chi2(z_bg, E_bg, z_p, fs8_p, H0, omega_m0, delta_neff):
    r_d = compute_rd(H0, omega_m0, delta_neff)
    dm_grid = (C_LIGHT / H0) * cumulative_trapezoid(1.0 / E_bg, z_bg, initial=0.0)
    dh_grid = (C_LIGHT / H0) / E_bg

    chi2 = 0.0
    for z_eff, val, sig in DESI_ISO_DATA:
        dm, dh = np.interp(z_eff, z_bg, dm_grid), np.interp(z_eff, z_bg, dh_grid)
        dv = (z_eff * dm ** 2 * dh) ** (1.0 / 3.0)
        chi2 += ((dv / r_d - val) / sig) ** 2

    for z_eff, val_m, sig_m, val_h, sig_h, r in DESI_ANISO_DATA:
        dm = np.interp(z_eff, z_bg, dm_grid) / r_d
        dh = np.interp(z_eff, z_bg, dh_grid) / r_d
        u_m = (dm - val_m) / sig_m
        u_h = (dh - val_h) / sig_h
        chi2 += (u_m ** 2 + u_h ** 2 - 2.0 * r * u_m * u_h) / (1.0 - r ** 2)

    for z_eff, val, sig in RSD_FS8_DATA:
        chi2 += ((np.interp(z_eff, z_p, fs8_p) - val) / sig) ** 2

    # Planck 2018 TT,TE,EE+lowE (without BAO)
    chi2 += ((delta_neff - (2.92 - 3.044)) / 0.19) ** 2
    chi2 += ((H0 - 67.27) / 0.60) ** 2
    return chi2


def log_prior(theta):
    phi_init, beta, delta_neff, omega_m0, H0 = theta
    if not (1.3 <= phi_init <= 3.0 and -0.08 <= beta <= 0.15 and 0.0 <= delta_neff <= 0.50 and 0.22 <= omega_m0 <= 0.40 and 63.0 <= H0 <= 72.0):
        return -np.inf
    return 0.0


def log_likelihood(theta):
    phi_init, beta, delta_neff, omega_m0, H0 = theta
    try:
        z_bg, E_bg, z_p, fs8_p = solve_theory(LAM_TH, phi_init, beta, delta_neff, omega_m0)
        return -0.5 * eval_chi2(z_bg, E_bg, z_p, fs8_p, H0, omega_m0, delta_neff)
    except Exception:
        return -np.inf


def log_prob(theta):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta)


if __name__ == "__main__":
    t0 = time.time()

    def lcdm_chi2(p):
        om, h0 = p
        if not (0.20 <= om <= 0.45 and 60.0 <= h0 <= 75.0):
            return 1e9
        z_bg, E_bg, z_p, fs8_p = solve_lcdm_params(om)
        return eval_chi2(z_bg, E_bg, z_p, fs8_p, h0, om, 0.0)

    res_lcdm = minimize(lcdm_chi2, [0.30, 67.5], method="Nelder-Mead")
    chi2_lcdm = res_lcdm.fun
    om_lcdm, h0_lcdm = res_lcdm.x
    print(f"Refitted LCDM (k=2): chi2={chi2_lcdm:.2f} at Omega_m0={om_lcdm:.4f}, H0={h0_lcdm:.2f}")

    # N_start sensitivity check
    ll_7 = log_likelihood([1.6, 0.05, 0.05, om_lcdm, h0_lcdm])
    z_bg8, E_bg8, z_p8, fs8_p8 = solve_theory(LAM_TH, 1.6, 0.05, 0.05, om_lcdm, N_start=-8.5)
    ll_8 = -0.5 * eval_chi2(z_bg8, E_bg8, z_p8, fs8_p8, h0_lcdm, om_lcdm, 0.05)
    print(f"N_start sensitivity (-7.0 vs -8.5): |Delta chi2| = {abs(-2*ll_7 - (-2*ll_8)):.4f}")

    # 5D MCMC at exact Weyl slope lambda_th = sqrt(2/3), marginalizing over phi_init
    ndim, nwalkers, nsteps, burn = 5, 24, 750, 250
    rng = np.random.default_rng(42)
    p0 = np.column_stack([
        rng.uniform(1.4, 2.6, nwalkers),
        rng.normal(0.0, 0.03, nwalkers),
        rng.uniform(0.01, 0.15, nwalkers),
        rng.normal(om_lcdm, 0.01, nwalkers),
        rng.normal(h0_lcdm, 0.4, nwalkers),
    ])

    with mp.Pool() as pool:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, pool=pool)
        sampler.run_mcmc(p0, nsteps, progress=False)

    tau = sampler.get_autocorr_time(quiet=True)
    samples = sampler.get_chain(discard=burn, flat=True)
    log_probs = sampler.get_log_prob(discard=burn, flat=True)
    chi2_min = -2.0 * np.max(log_probs)

    n_data = 18
    aic_lcdm = chi2_lcdm + 2 * 2
    aic_rel = chi2_min + 2 * 5
    bic_lcdm = chi2_lcdm + 2 * np.log(n_data)
    bic_rel = chi2_min + 5 * np.log(n_data)

    print(f"Weyl Theory (k=5, lambda_th=sqrt(2/3)) in {time.time() - t0:.1f}s | chi2_min={chi2_min:.2f}")
    print(f"Delta chi2 = {chi2_min - chi2_lcdm:+.2f} | Delta AIC = {aic_rel - aic_lcdm:+.2f} | Delta BIC = {bic_rel - bic_lcdm:+.2f}")
    print(f"Autocorrelation times tau = {np.round(tau, 1)} | ESS ~ {int(samples.shape[0] / np.max(tau))}")
    for i, name in enumerate(["phi_init", "beta_eff", "Delta N_eff", "Omega_m0", "H0"]):
        q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])
        q025, q975 = np.percentile(samples[:, i], [2.5, 97.5])
        print(f"  {name:12s}: {q50:7.4f} (+{q84-q50:.4f}/-{q50-q16:.4f}) [68%] | [{q025:.4f}, {q975:.4f}] [95%]")

    fig = corner.corner(
        samples,
        labels=[r"$\phi_{\rm init}/M_{\rm Pl}$", r"$\beta_{\rm eff}$", r"$\Delta N_{\rm eff}$", r"$\Omega_{m,0}$", r"$H_0$ [km/s/Mpc]"],
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_fmt=".3f",
        truths=[None, 0.0, 0.0, om_lcdm, h0_lcdm],
    )
    fig.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/mcmc_corner.png", dpi=180)
