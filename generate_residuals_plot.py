import numpy as np
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt
import mcmc_fit as mf

H0_LCDM, OM_LCDM = 67.25, 0.2906
lam_th = mf.LAM_TH

z_l, E_l, z_lp, fs8_lp, _ = mf.solve_lcdm_params(OM_LCDM)
rd_l = mf.compute_rd(H0_LCDM, OM_LCDM, 0.0)
dm_l = (mf.C_LIGHT / H0_LCDM) * cumulative_trapezoid(1.0 / E_l, z_l, initial=0.0)
dh_l = (mf.C_LIGHT / H0_LCDM) / E_l

z_th, E_th, z_th_p, fs8_th, _ = mf.solve_theory(lam_th, 1.6, 0.0, 0.2991, 1.0)
rd_th = mf.compute_rd(67.21, 0.2991, 0.0)
dm_th = (mf.C_LIGHT / 67.21) * cumulative_trapezoid(1.0 / E_th, z_th, initial=0.0)
dh_th = (mf.C_LIGHT / 67.21) / E_th

dneff_bf, supp_bf = mf.light_sector_effects(0.0532, 0.2991, 67.21)
z_bf, E_bf, z_bf_p, fs8_bf, _ = mf.solve_theory(lam_th, 2.56, dneff_bf, 0.2991, supp_bf)
rd_bf = mf.compute_rd(67.21, 0.2991, dneff_bf)
dm_bf = (mf.C_LIGHT / 67.21) * cumulative_trapezoid(1.0 / E_bf, z_bf, initial=0.0)
dh_bf = (mf.C_LIGHT / 67.21) / E_bf

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
z_grid = np.linspace(0.2, 2.5, 200)

axes[0].plot(z_grid, np.interp(z_grid, z_l, dm_l) / (rd_l * z_grid), "k--", lw=1.5, label=r"$\Lambda$CDM (refit)")
axes[0].plot(z_grid, np.interp(z_grid, z_th, dm_th) / (rd_th * z_grid), lw=2.0, label=r"Weyl Theory ($\phi_{\rm init}=1.6, f_{\rm light}=0$)")
axes[0].plot(z_grid, np.interp(z_grid, z_bf, dm_bf) / (rd_bf * z_grid), lw=1.6, ls="-.", label=r"Joint MCMC Median ($f_{\rm light}=0.053$)")
axes[0].errorbar([x[0] for x in mf.DESI_ANISO_DATA], [x[1] / x[0] for x in mf.DESI_ANISO_DATA],
                 yerr=[x[2] / x[0] for x in mf.DESI_ANISO_DATA], fmt="o", color="crimson", capsize=3, ms=5, label="DESI 2024 VI")
axes[0].set(xlabel="Redshift $z$", ylabel=r"$D_M(z) / (z\,r_d)$", title="Transverse BAO Distance")
axes[0].legend(fontsize=7.5)
axes[0].grid(alpha=0.3)

axes[1].plot(z_grid, np.interp(z_grid, z_l, dh_l) / rd_l, "k--", lw=1.5, label=r"$\Lambda$CDM (refit)")
axes[1].plot(z_grid, np.interp(z_grid, z_th, dh_th) / rd_th, lw=2.0, label=r"Weyl Theory ($\phi_{\rm init}=1.6, f_{\rm light}=0$)")
axes[1].plot(z_grid, np.interp(z_grid, z_bf, dh_bf) / rd_bf, lw=1.6, ls="-.", label=r"Joint MCMC Median ($f_{\rm light}=0.053$)")
axes[1].errorbar([x[0] for x in mf.DESI_ANISO_DATA], [x[3] for x in mf.DESI_ANISO_DATA],
                 yerr=[x[4] for x in mf.DESI_ANISO_DATA], fmt="s", color="crimson", capsize=3, ms=5, label="DESI 2024 VI")
axes[1].set(xlabel="Redshift $z$", ylabel=r"$D_H(z) / r_d$", title="Radial BAO Hubble Distance")
axes[1].legend(fontsize=7.5)
axes[1].grid(alpha=0.3)

z_pgrid = np.linspace(0.05, 1.8, 150)
axes[2].plot(z_pgrid, np.interp(z_pgrid, z_lp, fs8_lp), "k--", lw=1.5, label=r"$\Lambda$CDM (refit)")
axes[2].plot(z_pgrid, np.interp(z_pgrid, z_th_p, fs8_th), lw=2.0, label=r"Weyl Theory ($f_{\rm light}=0$)")
axes[2].plot(z_pgrid, np.interp(z_pgrid, z_bf_p, fs8_bf), lw=1.6, ls="-.", label=r"Joint MCMC Median ($f_{\rm light}=0.053$)")
axes[2].errorbar([x[0] for x in mf.RSD_FS8_DATA], [x[1] for x in mf.RSD_FS8_DATA], yerr=[x[2] for x in mf.RSD_FS8_DATA],
                 fmt="^", color="navy", capsize=3, ms=5.5, label="BOSS/eBOSS DR16 RSD")
axes[2].set(xlabel="Redshift $z$", ylabel=r"$f\sigma_8(z)$", title="Linear Growth Rate")
axes[2].legend(fontsize=7.5)
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/data_vs_model_residuals.png", dpi=180)
plt.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/data_comparison.png", dpi=180)
