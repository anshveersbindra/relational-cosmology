import sys
import time
import multiprocessing as mp
sys.path.insert(0, "/Users/anshveerbindra/Documents/Relational Cosmology")
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import brentq, minimize
import matplotlib.pyplot as plt
import emcee
import corner
import mcmc_fit as mf

LAM_TH = np.sqrt(2.0 / 3.0)
RSD_WITH_6DF = [(0.067, 0.423, 0.055)] + list(mf.RSD_FS8_DATA)


def eval_chi2_6df(zb, eb, zp, fp, s8v, h0, om, s8_obs=mf.S8_DES_Y3):
    c_cmb, c_bao, _, c_s8, _ = mf.eval_chi2_parts(zb, eb, zp, fp, s8v, h0, om, 0.0, s8_obs, "dr2")
    c_rsd = sum(((np.interp(z, zp, fp) - v) / s) ** 2 for z, v, s in RSD_WITH_6DF)
    return c_cmb, c_bao, c_rsd, c_s8, c_cmb + c_bao + c_rsd + c_s8


def solve_momentum_theory(lam, phi_init, xi_rel, omega_m0, H0):
    omh2 = omega_m0 * (H0 / 100.0) ** 2
    _, s8_camb_0 = mf.light_sector_effects(0.0, omh2)
    _, omega_r0 = mf.omega_rad(H0, 0.0)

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

    rho_phi = 0.5 * (E ** 2) * (dphi ** 2) / 3.0 + V_rel(phi, V0_opt)
    p_phi = 0.5 * (E ** 2) * (dphi ** 2) / 3.0 - V_rel(phi, V0_opt)
    w_phi = p_phi / rho_phi
    a_bg = np.exp(N_bg)
    m_fit = a_bg >= 0.5
    A = np.column_stack([np.ones(np.sum(m_fit)), 1.0 - a_bg[m_fit]])
    w0, wa = np.linalg.lstsq(A, w_phi[m_fit], rcond=None)[0]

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
        gamma_rel = xi_rel * (dph ** 2) * e2 / (3.0 * rm)
        return [dd, -(2.0 + de_e + gamma_rel) * dd + (1.5 / e2) * rm * d]

    a_init = np.exp(N_p[0])
    sol_g = solve_ivp(growth_ode, [N_p[0], 0.0], [a_init, a_init], t_eval=N_p, rtol=1e-4, atol=1e-6)
    delta_m = sol_g.y[0]
    f_growth = sol_g.y[1] / delta_m

    omega_L0 = 1.0 - omega_m0 - omega_r0
    def lcdm_g_ode(N_val, y):
        d, dd = y
        rm = omega_m0 * np.exp(-3.0 * N_val)
        rr_v = omega_r0 * np.exp(-4.0 * N_val)
        e2 = rm + rr_v + omega_L0
        de_e = -1.5 * (rm + (4.0 / 3.0) * rr_v) / e2
        return [dd, -(2.0 + de_e) * dd + (1.5 / e2) * rm * d]
    sol_gl = solve_ivp(lcdm_g_ode, [N_p[0], 0.0], [a_init, a_init], t_eval=N_p, rtol=1e-4, atol=1e-6)
    growth_ratio = delta_m[-1] / sol_gl.y[0, -1]

    sigma8_0 = s8_camb_0 * growth_ratio
    sigma8_z = (delta_m / delta_m[-1]) * sigma8_0
    fsigma8 = f_growth * sigma8_z
    S8_0 = sigma8_0 * np.sqrt(omega_m0 / 0.3)

    gamma_grid = xi_rel * (dphi ** 2) * (E ** 2) / (3.0 * omega_m0 * np.exp(-3.0 * N_bg))
    return z_bg[::-1], E[::-1], (np.exp(-N_p) - 1.0)[::-1], fsigma8[::-1], S8_0, w0, wa, w_phi[::-1], gamma_grid[::-1]


def log_prob_mom(theta):
    phi_init, gamma_rel, omega_m0, H0 = theta
    if not (0.8 <= phi_init <= 4.0 and 0.0 <= gamma_rel <= 250.0 and 0.25 <= omega_m0 <= 0.38 and 64.0 <= H0 <= 72.0):
        return -np.inf
    try:
        zb, eb, zp, fp, s8v, _, _, _, _ = solve_momentum_theory(LAM_TH, phi_init, gamma_rel, omega_m0, H0)
        return -0.5 * eval_chi2_6df(zb, eb, zp, fp, s8v, H0, omega_m0, mf.S8_DES_Y3)[4]
    except Exception:
        return -np.inf


if __name__ == "__main__":
    t0 = time.time()

    def lcdm_chi2(p):
        om, h0 = p
        if not (0.25 <= om <= 0.38 and 64.0 <= h0 <= 72.0):
            return 1e9
        zb, eb, zp, fp, s8v = mf.solve_lcdm_params(om, h0)
        return eval_chi2_6df(zb, eb, zp, fp, s8v, h0, om, mf.S8_DES_Y3)[4]

    res_l = minimize(lcdm_chi2, [0.319, 67.7], method="Nelder-Mead")
    chi2_lcdm = res_l.fun
    om_l, h0_l = res_l.x
    zb_l, eb_l, zp_l, fp_l, s8_l = mf.solve_lcdm_params(om_l, h0_l)
    parts_l = eval_chi2_6df(zb_l, eb_l, zp_l, fp_l, s8_l, h0_l, om_l, mf.S8_DES_Y3)
    print(f"Refitted LCDM (k=2, 23 pts DESI DR2 + 6dFGS + DES Y3): chi2={chi2_lcdm:.2f} at Om={om_l:.4f}, H0={h0_l:.2f}, S8={s8_l:.4f}")

    ndim, nwalkers, nsteps, burn = 4, 24, 3000, 600
    rng = np.random.default_rng(7)
    p0 = np.column_stack([
        rng.uniform(1.8, 3.0, nwalkers),
        rng.uniform(40.0, 220.0, nwalkers),
        rng.normal(0.325, 0.005, nwalkers),
        rng.normal(67.2, 0.3, nwalkers),
    ])

    with mp.Pool() as pool:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob_mom, pool=pool)
        sampler.run_mcmc(p0, nsteps, progress=False)

    tau = sampler.get_autocorr_time(quiet=True)
    rhat = mf.gelman_rubin(sampler.get_chain(discard=burn))
    samples = sampler.get_chain(discard=burn, flat=True)
    lps = sampler.get_log_prob(discard=burn, flat=True)
    chi2_min = -2.0 * np.max(lps)
    n_data = 23
    print(f"Momentum-Exchange MCMC (k=4, 23 pts) in {time.time() - t0:.1f}s | chi2_min={chi2_min:.2f}")
    print(f"Delta chi2 = {chi2_min - chi2_lcdm:+.2f} | Delta AIC = {chi2_min - chi2_lcdm + 4:+.2f} | Delta BIC = {chi2_min - chi2_lcdm + 2*np.log(n_data):+.2f}")
    print(f"tau = {np.round(tau, 1)} | ESS ~ {int(samples.shape[0] / np.max(tau))} | R-hat = {np.round(rhat, 4)}")
    for i, name in enumerate(["phi_init", "gamma_rel", "Omega_m0", "H0"]):
        q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])
        q025, q975 = np.percentile(samples[:, i], [2.5, 97.5])
        print(f"  {name:12s}: {q50:7.4f} (+{q84-q50:.4f}/-{q50-q16:.4f}) [68%] | [{q025:.4f}, {q975:.4f}] [95%]")

    best = samples[np.argmax(lps)]
    zb_b, eb_b, zp_b, fp_b, s8_b, w0_b, wa_b, w_grid_b, gam_grid_b = solve_momentum_theory(LAM_TH, *best)
    parts_b = eval_chi2_6df(zb_b, eb_b, zp_b, fp_b, s8_b, best[3], best[2], mf.S8_DES_Y3)
    print(f"\nBest fit: phi_init={best[0]:.3f}, gamma_rel={best[1]:.2f}, Om={best[2]:.4f}, H0={best[3]:.2f}, S8={s8_b:.4f}, w0={w0_b:.3f}, wa={wa_b:.3f}, fs8(0)={fp_b[0]:.3f}")
    print("Gamma_rel(z) at z=[0, 0.5, 1.5, 3, 10, 1000]:", [f"{np.interp(zv, zb_b, gam_grid_b):.2e}" for zv in [0, 0.5, 1.5, 3, 10, 1000]])
    print(f"Per-dataset breakdown:")
    print(f"  LCDM     : CMB={parts_l[0]:.2f}, BAO={parts_l[1]:.2f}, RSD={parts_l[2]:.2f}, S8={parts_l[3]:.2f}, Total={parts_l[4]:.2f}")
    print(f"  Momentum : CMB={parts_b[0]:.2f}, BAO={parts_b[1]:.2f}, RSD={parts_b[2]:.2f}, S8={parts_b[3]:.2f}, Total={parts_b[4]:.2f}")

    # Corner plot
    fig = corner.corner(
        samples,
        labels=[r"$\phi_{\rm init}/M_{\rm Pl}$", r"$\gamma_{\rm rel}$", r"$\Omega_{m,0}$", r"$H_0$ [km/s/Mpc]"],
        color="tab:purple",
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_fmt=".3f",
        truths=[None, 0.0, om_l, h0_l],
    )
    fig.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/relational_momentum_paper/mcmc_corner_momentum.png", dpi=180)

    # Dynamics & Residuals 3-panel plot
    omh2_l = om_l * (h0_l / 100.0) ** 2
    zd_l = 1291.0 * (omh2_l ** 0.251) / (1.0 + 0.659 * (omh2_l ** 0.828)) * (1.0 + 0.313 * (omh2_l ** -0.419) * (1.0 + 0.607 * (omh2_l ** 0.674)) * (mf.OMB_H2 ** (0.238 * (omh2_l ** 0.223))))
    rd_l = mf.rs_exact(zd_l, h0_l, om_l, 0.0)
    dm_l = (mf.C_LIGHT / h0_l) * cumulative_trapezoid(1.0 / eb_l, zb_l, initial=0.0)

    omh2_b = best[2] * (best[3] / 100.0) ** 2
    zd_b = 1291.0 * (omh2_b ** 0.251) / (1.0 + 0.659 * (omh2_b ** 0.828)) * (1.0 + 0.313 * (omh2_b ** -0.419) * (1.0 + 0.607 * (omh2_b ** 0.674)) * (mf.OMB_H2 ** (0.238 * (omh2_b ** 0.223))))
    rd_b = mf.rs_exact(zd_b, best[3], best[2], 0.0)
    dm_b = (mf.C_LIGHT / best[3]) * cumulative_trapezoid(1.0 / eb_b, zb_b, initial=0.0)

    fig2, ax2 = plt.subplots(1, 3, figsize=(13.5, 4.3))
    z_g = np.geomspace(1e-2, 1000.0, 300)
    ax2[0].loglog(z_g, np.maximum(np.interp(z_g, zb_b, gam_grid_b), 1e-8), color="tab:purple", lw=2.0, label=r"Momentum Drag $\Gamma_{\rm rel}(z)$")
    ax2[0].axhline(1e-3, color="gray", ls=":", lw=1.0, label=r"$10^{-3}$ threshold")
    ax2[0].set(xlabel="Redshift $z$", ylabel=r"$\Gamma_{\rm rel}(z)$", title=r"$\Gamma_{\rm rel}(z)$ over $z \in [0.01, 1000]$")
    ax2[0].set_ylim(1e-7, 10.0)
    ax2[0].legend(fontsize=7.5)
    ax2[0].grid(alpha=0.3, which="both")

    z_bao = np.linspace(0.2, 2.5, 200)
    ax2[1].plot(z_bao, np.interp(z_bao, zb_l, dm_l) / (rd_l * z_bao), "k--", lw=1.5, label=r"$\Lambda$CDM")
    ax2[1].plot(z_bao, np.interp(z_bao, zb_b, dm_b) / (rd_b * z_bao), color="tab:purple", lw=2.0, label="Momentum-Exchange")
    ax2[1].errorbar([x[0] for x in mf.DESI_DR2_ANISO], [x[1] / x[0] for x in mf.DESI_DR2_ANISO],
                    yerr=[np.sqrt(x[2]) / x[0] for x in mf.DESI_DR2_ANISO], fmt="o", color="crimson", capsize=3, ms=5, label="DESI DR2 (2025)")
    ax2[1].set(xlabel="Redshift $z$", ylabel=r"$D_M(z) / (z\,r_d)$", title="DESI DR2 Transverse BAO")
    ax2[1].legend(fontsize=7.5)
    ax2[1].grid(alpha=0.3)

    z_rsd = np.linspace(0.0, 1.8, 150)
    ax2[2].plot(z_rsd, np.interp(z_rsd, zp_l, fp_l), "k--", lw=1.5, label=rf"$\Lambda$CDM ($S_8={s8_l:.3f}$)")
    ax2[2].plot(z_rsd, np.interp(z_rsd, zp_b, fp_b), color="tab:purple", lw=2.0, label=rf"Momentum-Exchange ($S_8={s8_b:.3f}$)")
    ax2[2].errorbar([x[0] for x in RSD_WITH_6DF], [x[1] for x in RSD_WITH_6DF], yerr=[x[2] for x in RSD_WITH_6DF],
                    fmt="^", color="navy", capsize=3, ms=5.5, label="6dFGS + BOSS/eBOSS RSD")
    ax2[2].set(xlabel="Redshift $z$", ylabel=r"$f\sigma_8(z)$", title=r"Linear Growth Rate down to $z=0$")
    ax2[2].legend(fontsize=7.5)
    ax2[2].grid(alpha=0.3)

    plt.tight_layout()
    fig2.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/relational_momentum_paper/momentum_dynamics_residuals.png", dpi=180)
    print("Saved plots in relational_momentum_paper/")
