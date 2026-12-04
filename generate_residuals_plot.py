import numpy as np
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt
import mcmc_fit as mf
from toy_model import solve_lcdm

H0 = 67.4
lam_th = np.sqrt(2.0 / 3.0)

lcdm = solve_lcdm()
idx_l = np.argsort(lcdm["z"])
z_l, E_l = lcdm["z"][idx_l], lcdm["E"][idx_l]
rd_l = mf.compute_rd(H0, 0.0)
dm_l = (mf.C_LIGHT / H0) * cumulative_trapezoid(1.0 / E_l, z_l, initial=0.0)
dh_l = (mf.C_LIGHT / H0) / E_l
idx_lp = np.argsort(lcdm["z_p"])
z_lp = lcdm["z_p"][idx_lp]
fs8_lp = (lcdm["f_growth"] * lcdm["delta_m"] * (mf.SIGMA8_REF / lcdm["delta_m"][-1]))[idx_lp]

z_th, E_th, z_th_p, fs8_th = mf.solve_fast(lam_th, 0.0, 0.05)
rd_th = mf.compute_rd(H0, 0.05)
dm_th = (mf.C_LIGHT / H0) * cumulative_trapezoid(1.0 / E_th, z_th, initial=0.0)
dh_th = (mf.C_LIGHT / H0) / E_th

z_bf, E_bf, z_bf_p, fs8_bf = mf.solve_fast(1.13, 0.037, 0.059)
rd_bf = mf.compute_rd(67.21, 0.059)
dm_bf = (mf.C_LIGHT / 67.21) * cumulative_trapezoid(1.0 / E_bf, z_bf, initial=0.0)
dh_bf = (mf.C_LIGHT / 67.21) / E_bf

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
z_grid = np.linspace(0.2, 2.5, 200)

bao_dm = [(z, v, s) for z, k, v, s in mf.DESI_BAO_DATA if k == "DM_rd"]
axes[0].plot(z_grid, np.interp(z_grid, z_l, dm_l) / (rd_l * z_grid), "k--", lw=1.5, label=r"$\Lambda$CDM")
axes[0].plot(z_grid, np.interp(z_grid, z_th, dm_th) / (rd_th * z_grid), lw=2.0, label=r"Theory ($\lambda_{\rm th}=\sqrt{2/3}, \beta=0$)")
axes[0].plot(z_grid, np.interp(z_grid, z_bf, dm_bf) / (rd_bf * z_grid), lw=1.6, ls="-.", label="MCMC Best Fit")
axes[0].errorbar([x[0] for x in bao_dm], [x[1] / x[0] for x in bao_dm], yerr=[x[2] / x[0] for x in bao_dm],
                 fmt="o", color="crimson", capsize=3, ms=5, label="DESI DR1 BAO")
axes[0].set(xlabel="Redshift $z$", ylabel=r"$D_M(z) / (z\,r_d)$", title="Transverse BAO Distance")
axes[0].legend(fontsize=7.5)
axes[0].grid(alpha=0.3)

bao_dh = [(z, v, s) for z, k, v, s in mf.DESI_BAO_DATA if k == "DH_rd"]
axes[1].plot(z_grid, np.interp(z_grid, z_l, dh_l) / rd_l, "k--", lw=1.5, label=r"$\Lambda$CDM")
axes[1].plot(z_grid, np.interp(z_grid, z_th, dh_th) / rd_th, lw=2.0, label=r"Theory ($\lambda_{\rm th}=\sqrt{2/3}$)")
axes[1].plot(z_grid, np.interp(z_grid, z_bf, dh_bf) / rd_bf, lw=1.6, ls="-.", label="MCMC Best Fit")
axes[1].errorbar([x[0] for x in bao_dh], [x[1] for x in bao_dh], yerr=[x[2] for x in bao_dh],
                 fmt="s", color="crimson", capsize=3, ms=5, label="DESI DR1 BAO")
axes[1].set(xlabel="Redshift $z$", ylabel=r"$D_H(z) / r_d$", title="Radial BAO Hubble Distance")
axes[1].legend(fontsize=7.5)
axes[1].grid(alpha=0.3)

z_pgrid = np.linspace(0.05, 1.8, 150)
axes[2].plot(z_pgrid, np.interp(z_pgrid, z_lp, fs8_lp), "k--", lw=1.5, label=r"$\Lambda$CDM")
axes[2].plot(z_pgrid, np.interp(z_pgrid, z_th_p, fs8_th), lw=2.0, label=r"Theory ($\lambda_{\rm th}=\sqrt{2/3}, \beta=0$)")
axes[2].plot(z_pgrid, np.interp(z_pgrid, z_bf_p, fs8_bf), lw=1.6, ls="-.", label=r"MCMC Best Fit ($\beta=0.037$)")
axes[2].errorbar([x[0] for x in mf.RSD_FS8_DATA], [x[1] for x in mf.RSD_FS8_DATA], yerr=[x[2] for x in mf.RSD_FS8_DATA],
                 fmt="^", color="navy", capsize=3, ms=5.5, label="BOSS/eBOSS DR16 RSD")
axes[2].set(xlabel="Redshift $z$", ylabel=r"$f\sigma_8(z)$", title="Linear Growth Rate")
axes[2].legend(fontsize=7.5)
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/data_vs_model_residuals.png", dpi=180)
