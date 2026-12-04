import numpy as np
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt
import mcmc_fit as mf

H0_LCDM, OM_LCDM = 67.66, 0.3196
lam_th = mf.LAM_TH

z_l, E_l, z_lp, fs8_lp, _ = mf.solve_lcdm_params(OM_LCDM, H0_LCDM)
rd_l = mf.rs_exact(
    1291.0 * ((OM_LCDM * (H0_LCDM / 100.0) ** 2) ** 0.251)
    / (1.0 + 0.659 * ((OM_LCDM * (H0_LCDM / 100.0) ** 2) ** 0.828))
    * (1.0 + 0.313 * ((OM_LCDM * (H0_LCDM / 100.0) ** 2) ** -0.419) * (1.0 + 0.607 * ((OM_LCDM * (H0_LCDM / 100.0) ** 2) ** 0.674)) * (mf.OMB_H2 ** (0.238 * ((OM_LCDM * (H0_LCDM / 100.0) ** 2) ** 0.223)))),
    H0_LCDM, OM_LCDM, 0.0
)
dm_l = (mf.C_LIGHT / H0_LCDM) * cumulative_trapezoid(1.0 / E_l, z_l, initial=0.0)
dh_l = (mf.C_LIGHT / H0_LCDM) / E_l

H0_BF, OM_BF, PHI_BF, FL_BF = 67.43, 0.3267, 2.99, 0.1131
omh2_bf = OM_BF * (H0_BF / 100.0) ** 2
dneff_bf, _ = mf.light_sector_effects(FL_BF, omh2_bf)
z_bf, E_bf, z_bf_p, fs8_bf, _ = mf.solve_theory(lam_th, PHI_BF, FL_BF, OM_BF, H0_BF)
zd_bf = (
    1291.0 * (omh2_bf ** 0.251) / (1.0 + 0.659 * (omh2_bf ** 0.828))
    * (1.0 + 0.313 * (omh2_bf ** -0.419) * (1.0 + 0.607 * (omh2_bf ** 0.674)) * (mf.OMB_H2 ** (0.238 * (omh2_bf ** 0.223))))
)
rd_bf = mf.rs_exact(zd_bf, H0_BF, OM_BF, dneff_bf)
dm_bf = (mf.C_LIGHT / H0_BF) * cumulative_trapezoid(1.0 / E_bf, z_bf, initial=0.0)
dh_bf = (mf.C_LIGHT / H0_BF) / E_bf

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
z_grid = np.linspace(0.2, 2.5, 200)

axes[0].plot(z_grid, np.interp(z_grid, z_l, dm_l) / (rd_l * z_grid), "k--", lw=1.5, label=r"$\Lambda$CDM (Planck+DESI DR2 refit)")
axes[0].plot(z_grid, np.interp(z_grid, z_bf, dm_bf) / (rd_bf * z_grid), lw=2.0, color="tab:blue", label=r"Multi-Sector ($f_{\rm light}=0.113$)")
axes[0].errorbar([x[0] for x in mf.DESI_DR2_ANISO], [x[1] / x[0] for x in mf.DESI_DR2_ANISO],
                 yerr=[np.sqrt(x[2]) / x[0] for x in mf.DESI_DR2_ANISO], fmt="o", color="crimson", capsize=3, ms=5, label="DESI DR2 (2025)")
axes[0].set(xlabel="Redshift $z$", ylabel=r"$D_M(z) / (z\,r_d)$", title="Transverse BAO Distance")
axes[0].legend(fontsize=7.5)
axes[0].grid(alpha=0.3)

axes[1].plot(z_grid, np.interp(z_grid, z_l, dh_l) / rd_l, "k--", lw=1.5, label=r"$\Lambda$CDM (Planck+DESI DR2 refit)")
axes[1].plot(z_grid, np.interp(z_grid, z_bf, dh_bf) / rd_bf, lw=2.0, color="tab:blue", label=r"Multi-Sector ($f_{\rm light}=0.113$)")
axes[1].errorbar([x[0] for x in mf.DESI_DR2_ANISO], [x[3] for x in mf.DESI_DR2_ANISO],
                 yerr=[np.sqrt(x[4]) for x in mf.DESI_DR2_ANISO], fmt="s", color="crimson", capsize=3, ms=5, label="DESI DR2 (2025)")
axes[1].set(xlabel="Redshift $z$", ylabel=r"$D_H(z) / r_d$", title="Radial BAO Hubble Distance")
axes[1].legend(fontsize=7.5)
axes[1].grid(alpha=0.3)

z_pgrid = np.linspace(0.05, 1.8, 150)
axes[2].plot(z_pgrid, np.interp(z_pgrid, z_lp, fs8_lp), "k--", lw=1.5, label=r"$\Lambda$CDM ($S_8=0.852$)")
axes[2].plot(z_pgrid, np.interp(z_pgrid, z_bf_p, fs8_bf), lw=2.0, color="tab:blue", label=r"Multi-Sector ($f_{\rm light}=0.113$)")
axes[2].errorbar([x[0] for x in mf.RSD_FS8_DATA], [x[1] for x in mf.RSD_FS8_DATA], yerr=[x[2] for x in mf.RSD_FS8_DATA],
                 fmt="^", color="navy", capsize=3, ms=5.5, label="BOSS/eBOSS DR16 RSD")
axes[2].set(xlabel="Redshift $z$", ylabel=r"$f\sigma_8(z)$", title="Linear Growth Rate")
axes[2].legend(fontsize=7.5)
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/data_vs_model_residuals.png", dpi=180)
plt.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/data_comparison.png", dpi=180)
