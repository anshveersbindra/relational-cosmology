import sys
import time
import multiprocessing as mp
sys.path.insert(0, "/Users/anshveerbindra/Documents/Relational Cosmology")
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import emcee
import corner
import mcmc_fit as mf

RSD_WITH_6DF = [(0.067, 0.423, 0.055)] + list(mf.RSD_FS8_DATA)
EPS_SPLIT = 0.02


def solve_2body_ddm(f_dec, gam_H0, om_m_early, H0, lnas=3.044, eps=EPS_SPLIT):
    omh2_early = om_m_early * (H0 / 100.0) ** 2
    _, s8_0_ref = mf.light_sector_effects(0.0, omh2_early)
    s8_0_ref *= np.sqrt(np.exp(lnas) / np.exp(3.044))
    _, or0 = mf.omega_rad(H0, 0.0)
    ob0 = mf.OMB_H2 / (H0 / 100.0) ** 2
    oc_early = om_m_early - ob0
    N_bg = np.linspace(-7.05, 0.0, 200)

    def int_bg(omL):
        def ode(N, y):
            r1, r2, rdr = y
            rb = ob0 * np.exp(-3.0 * N)
            rc_s = (1.0 - f_dec) * oc_early * np.exp(-3.0 * N)
            rr = or0 * np.exp(-4.0 * N)
            E = np.sqrt(max(rb + rc_s + r1 + r2 + rdr + rr + omL, 1e-8))
            dec = (gam_H0 / E) * r1
            return [-3.0 * r1 - dec, -3.0 * r2 + (1.0 - eps) * dec, -4.0 * rdr + eps * dec]

        return solve_ivp(ode, [N_bg[0], 0.0], [f_dec * oc_early * np.exp(-3.0 * N_bg[0]), 0.0, 0.0], t_eval=N_bg, rtol=1e-5, atol=1e-7)

    omL_g = 1.0 - om_m_early - or0
    for _ in range(6):
        sol = int_bg(omL_g)
        E2_0 = ob0 + (1.0 - f_dec) * oc_early + sol.y[0, -1] + sol.y[1, -1] + sol.y[2, -1] + or0 + omL_g
        omL_g += 1.0 - E2_0
    sol = int_bg(omL_g)
    r1, r2, rdr = sol.y
    rb = ob0 * np.exp(-3.0 * N_bg)
    rc_s = (1.0 - f_dec) * oc_early * np.exp(-3.0 * N_bg)

    k_fs = 3.33e-4 / max(eps, 1e-4)  # h/Mpc at z=0
    fs_weight = 1.0 / (1.0 + (k_fs / 0.2) ** 2)
    rm_tot = rb + rc_s + r1 + r2
    rm_clust = rb + rc_s + r1 + (1.0 - fs_weight) * r2
    E = np.sqrt(rm_tot + rdr + or0 * np.exp(-4.0 * N_bg) + omL_g)
    om_m0_eff = rm_tot[-1]

    N_p = N_bg[N_bg >= -4.6]
    e_grad = np.gradient(E, N_bg)

    def gode(Nv, y):
        d, dd = y
        rmv = np.interp(Nv, N_bg, rm_clust)
        ev = np.interp(Nv, N_bg, E)
        ep = np.interp(Nv, N_bg, e_grad)
        return [dd, -(2.0 + ep / ev) * dd + (1.5 / (ev ** 2)) * rmv * d]

    ai = np.exp(N_p[0])
    sg = solve_ivp(gode, [N_p[0], 0.0], [ai, ai], t_eval=N_p, rtol=1e-4, atol=1e-6)
    dm = sg.y[0]
    fg = sg.y[1] / dm

    def lode(Nv, y):
        d, dd = y
        rm = om_m_early * np.exp(-3.0 * Nv)
        rrv = or0 * np.exp(-4.0 * Nv)
        e2 = rm + rrv + (1.0 - om_m_early - or0)
        return [dd, -(2.0 - 1.5 * (rm + 4.0 / 3.0 * rrv) / e2) * dd + (1.5 / e2) * rm * d]

    sgl = solve_ivp(lode, [N_p[0], 0.0], [ai, ai], t_eval=N_p, rtol=1e-4, atol=1e-6)
    s8_0 = s8_0_ref * (dm[-1] / sgl.y[0, -1])
    fs8 = fg * (dm / dm[-1]) * s8_0
    S8 = s8_0 * np.sqrt(om_m0_eff / 0.3)
    dneff_0 = rdr[-1] / 1.2e-5
    return (np.exp(-N_bg) - 1.0)[::-1], E[::-1], (np.exp(-N_p) - 1.0)[::-1], fs8[::-1], S8, om_m0_eff, dneff_0, (rm_clust / rm_tot)[::-1]


def eval_ddm_parts(zb, eb, zp, fp, s8v, h0, om_early, lnas, s8_obs=mf.S8_DES_Y3):
    c_cmb, c_bao, _, c_s8, _ = mf.eval_chi2_parts(zb, eb, zp, fp, s8v, h0, om_early, 0.0, s8_obs, "dr2")
    c_rsd = sum(((np.interp(z, zp, fp) - v) / s) ** 2 for z, v, s in RSD_WITH_6DF)
    c_as = ((lnas - 3.044) / 0.014) ** 2
    return c_cmb + c_as, c_bao, c_rsd, c_s8, c_cmb + c_as + c_bao + c_rsd + c_s8


def log_prob_ddm(theta):
    f_dec, gam_H0, om_e, H0, lnas = theta
    if not (0.0 <= f_dec <= 0.85 and 0.05 <= gam_H0 <= 5.0 and 0.25 <= om_e <= 0.38 and 64.0 <= H0 <= 72.0 and 2.95 <= lnas <= 3.15):
        return -np.inf
    try:
        zb, eb, zp, fp, s8v, _, _, _ = solve_2body_ddm(f_dec, gam_H0, om_e, H0, lnas)
        return -0.5 * eval_ddm_parts(zb, eb, zp, fp, s8v, H0, om_e, lnas, mf.S8_DES_Y3)[4]
    except Exception:
        return -np.inf


if __name__ == "__main__":
    t0 = time.time()

    def l_fn(p):
        om, h0, lnas = p
        if not (0.25 <= om <= 0.38 and 64.0 <= h0 <= 72.0 and 2.95 <= lnas <= 3.15):
            return 1e9
        zb, eb, zp, fp, s8v = mf.solve_lcdm_params(om, h0)
        sc = np.sqrt(np.exp(lnas) / np.exp(3.044))
        return eval_ddm_parts(zb, eb, zp, fp * sc, s8v * sc, h0, om, lnas, mf.S8_DES_Y3)[4]

    res_l = minimize(l_fn, [0.320, 67.6, 3.044], method="Nelder-Mead")
    chi2_lcdm = res_l.fun
    om_l, h0_l, lnas_l = res_l.x
    zb_l, eb_l, zp_l, fp_l, s8_l = mf.solve_lcdm_params(om_l, h0_l)
    sc_l = np.sqrt(np.exp(lnas_l) / np.exp(3.044))
    fp_l *= sc_l
    s8_l *= sc_l
    parts_l = eval_ddm_parts(zb_l, eb_l, zp_l, fp_l, s8_l, h0_l, om_l, lnas_l, mf.S8_DES_Y3)
    print(f"Refitted LCDM (k=3, free As, 23 pts): chi2={chi2_lcdm:.2f} at Om={om_l:.4f}, H0={h0_l:.2f}, lnAs={lnas_l:.4f}, S8={s8_l:.4f}")

    ndim, nwalkers, nsteps, burn = 5, 24, 4000, 800
    rng = np.random.default_rng(19)
    p0 = np.column_stack([
        rng.uniform(0.20, 0.55, nwalkers),
        rng.uniform(0.50, 2.50, nwalkers),
        rng.normal(0.325, 0.004, nwalkers),
        rng.normal(67.2, 0.3, nwalkers),
        rng.normal(3.044, 0.014, nwalkers),
    ])

    with mp.Pool() as pool:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob_ddm, pool=pool)
        sampler.run_mcmc(p0, nsteps, progress=False)

    tau = sampler.get_autocorr_time(quiet=True)
    rhat = mf.gelman_rubin(sampler.get_chain(discard=burn))
    samples = sampler.get_chain(discard=burn, flat=True)
    lps = sampler.get_log_prob(discard=burn, flat=True)
    chi2_min = -2.0 * np.max(lps)
    n_data = 23
    print(f"2-Body DDM 5D MCMC (k=5, eps=0.02, 23 pts) in {time.time() - t0:.1f}s | chi2_min={chi2_min:.2f}")
    print(f"Delta chi2 = {chi2_min - chi2_lcdm:+.2f} | Delta AIC = {chi2_min - chi2_lcdm + 4:+.2f} | Delta BIC = {chi2_min - chi2_lcdm + 2*np.log(n_data):+.2f}")
    print(f"tau = {np.round(tau, 1)} | ESS ~ {int(samples.shape[0] / np.max(tau))} | R-hat = {np.round(rhat, 4)}")
    for i, name in enumerate(["f_dec", "Gamma/H0", "Omega_m_early", "H0", "ln(10^10 As)"]):
        q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])
        q025, q975 = np.percentile(samples[:, i], [2.5, 97.5])
        print(f"  {name:14s}: {q50:7.4f} (+{q84-q50:.4f}/-{q50-q16:.4f}) [68%] | [{q025:.4f}, {q975:.4f}] [95%]")

    best = samples[np.argmax(lps)]
    zb_b, eb_b, zp_b, fp_b, s8_b, om0_eff_b, dn0_b, clust_frac_b = solve_2body_ddm(*best)
    parts_b = eval_ddm_parts(zb_b, eb_b, zp_b, fp_b, s8_b, best[3], best[2], best[4], mf.S8_DES_Y3)
    print(f"\nBest fit: f_dec={best[0]:.3f}, Gam/H0={best[1]:.3f}, Om_early={best[2]:.4f}, Om0_eff={om0_eff_b:.4f}, H0={best[3]:.2f}, lnAs={best[4]:.4f}, S8={s8_b:.4f}, fs8(0)={fp_b[0]:.3f}, dNeff(0)={dn0_b:.1f}")
    print("Per-dataset breakdown:")
    print(f"  LCDM      : CMB+As={parts_l[0]:.2f}, BAO={parts_l[1]:.2f}, RSD={parts_l[2]:.2f}, S8={parts_l[3]:.2f}, Total={parts_l[4]:.2f}")
    print(f"  2Body-DDM : CMB+As={parts_b[0]:.2f}, BAO={parts_b[1]:.2f}, RSD={parts_b[2]:.2f}, S8={parts_b[3]:.2f}, Total={parts_b[4]:.2f}")

    fig = corner.corner(
        samples,
        labels=[r"$f_{\rm dec}$", r"$\Gamma_{\rm dec}/H_0$", r"$\Omega_{m,\text{early}}$", r"$H_0$ [km/s/Mpc]", r"$\ln(10^{10}A_s)$"],
        color="teal",
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_fmt=".3f",
        truths=[0.0, None, om_l, h0_l, lnas_l],
    )
    fig.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/relational_decay_paper/mcmc_corner_ddm.png", dpi=180)

    omh2_l = om_l * (h0_l / 100.0) ** 2
    zd_l = 1291.0 * (omh2_l ** 0.251) / (1.0 + 0.659 * (omh2_l ** 0.828)) * (1.0 + 0.313 * (omh2_l ** -0.419) * (1.0 + 0.607 * (omh2_l ** 0.674)) * (mf.OMB_H2 ** (0.238 * (omh2_l ** 0.223))))
    rd_l = mf.rs_exact(zd_l, h0_l, om_l, 0.0)
    dm_l = (mf.C_LIGHT / h0_l) * cumulative_trapezoid(1.0 / eb_l, zb_l, initial=0.0)

    omh2_b = best[2] * (best[3] / 100.0) ** 2
    zd_b = 1291.0 * (omh2_b ** 0.251) / (1.0 + 0.659 * (omh2_b ** 0.828)) * (1.0 + 0.313 * (omh2_b ** -0.419) * (1.0 + 0.607 * (omh2_b ** 0.674)) * (mf.OMB_H2 ** (0.238 * (omh2_b ** 0.223))))
    rd_b = mf.rs_exact(zd_b, best[3], best[2], 0.0)
    dm_b = (mf.C_LIGHT / best[3]) * cumulative_trapezoid(1.0 / eb_b, zb_b, initial=0.0)

    fig2, ax2 = plt.subplots(1, 3, figsize=(13.5, 4.3))
    z_g = np.linspace(0.0, 3.0, 200)
    ax2[0].axhline(1.0, color="k", ls="--", lw=1.5, label=r"$\Lambda$CDM ($f_{\rm clust}=1$)")
    ax2[0].plot(z_g, np.interp(z_g, zb_b, clust_frac_b), color="teal", lw=2.0, label=r"2-Body DDM ($\epsilon=0.02$)")
    ax2[0].set(xlabel="Redshift $z$", ylabel=r"$\rho_{m,\text{clust}}(z) / \rho_{m,\text{tot}}(z)$", title="Warm-Kick Clustering Fraction")
    ax2[0].legend(fontsize=7.5)
    ax2[0].grid(alpha=0.3)

    z_bao = np.linspace(0.2, 2.5, 200)
    ax2[1].plot(z_bao, np.interp(z_bao, zb_l, dm_l) / (rd_l * z_bao), "k--", lw=1.5, label=r"$\Lambda$CDM")
    ax2[1].plot(z_bao, np.interp(z_bao, zb_b, dm_b) / (rd_b * z_bao), color="teal", lw=2.0, label="2-Body DDM")
    ax2[1].errorbar([x[0] for x in mf.DESI_DR2_ANISO], [x[1] / x[0] for x in mf.DESI_DR2_ANISO],
                    yerr=[np.sqrt(x[2]) / x[0] for x in mf.DESI_DR2_ANISO], fmt="o", color="crimson", capsize=3, ms=5, label="DESI DR2 (2025)")
    ax2[1].set(xlabel="Redshift $z$", ylabel=r"$D_M(z) / (z\,r_d)$", title="DESI DR2 Transverse BAO")
    ax2[1].legend(fontsize=7.5)
    ax2[1].grid(alpha=0.3)

    z_rsd = np.linspace(0.0, 1.8, 150)
    ax2[2].plot(z_rsd, np.interp(z_rsd, zp_l, fp_l), "k--", lw=1.5, label=rf"$\Lambda$CDM ($S_8={s8_l:.3f}$)")
    ax2[2].plot(z_rsd, np.interp(z_rsd, zp_b, fp_b), color="teal", lw=2.0, label=rf"2-Body DDM ($S_8={s8_b:.3f}$)")
    ax2[2].errorbar([x[0] for x in RSD_WITH_6DF], [x[1] for x in RSD_WITH_6DF], yerr=[x[2] for x in RSD_WITH_6DF],
                    fmt="^", color="navy", capsize=3, ms=5.5, label="6dFGS + BOSS/eBOSS RSD")
    ax2[2].set(xlabel="Redshift $z$", ylabel=r"$f\sigma_8(z)$", title=r"Linear Growth Rate down to $z=0$")
    ax2[2].legend(fontsize=7.5)
    ax2[2].grid(alpha=0.3)

    plt.tight_layout()
    fig2.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/relational_decay_paper/ddm_dynamics_residuals.png", dpi=180)
    print("Saved plots in relational_decay_paper/")
