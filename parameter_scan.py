import numpy as np
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt
from toy_model import RelationalCosmology, solve_lcdm, OMEGA_B0, OMEGA_DM0


def compute_observables(model_res, lcdm_res):
    z = model_res["z"]
    idx = np.argsort(z)
    z_s, E_s = z[idx], model_res["E"][idx]

    idx_l = np.argsort(lcdm_res["z"])
    z_lcdm_s, E_lcdm_s = lcdm_res["z"][idx_l], lcdm_res["E"][idx_l]

    dm = cumulative_trapezoid(1.0 / E_s, z_s, initial=0.0)
    dm_lcdm = cumulative_trapezoid(1.0 / E_lcdm_s, z_lcdm_s, initial=0.0)

    mask_bao = (z_s >= 0.1) & (z_s <= 2.0)
    dm_interp_lcdm = np.interp(z_s[mask_bao], z_lcdm_s, dm_lcdm)
    max_dm_dev = np.max(np.abs(dm[mask_bao] / dm_interp_lcdm - 1.0)) * 100.0

    a_s = 1.0 / (1.0 + z_s)
    w_s = model_res["w_phi"][idx]
    mask_cpl = (z_s >= 0.0) & (z_s <= 1.0)
    x = 1.0 - a_s[mask_cpl]
    w0_fit, wa_fit = np.linalg.lstsq(np.vstack([np.ones_like(x), x]).T, w_s[mask_cpl], rcond=None)[0]

    sigma8_0 = model_res["delta_m"][-1] * (0.811 / lcdm_res["delta_m"][-1])
    S8 = sigma8_0 * np.sqrt((OMEGA_B0 + OMEGA_DM0) / 0.3)

    return {
        "w0": w_s[0],
        "w0_cpl": w0_fit,
        "wa_cpl": wa_fit,
        "sigma8_0": sigma8_0,
        "S8": S8,
        "max_dm_dev_pct": max_dm_dev,
    }


if __name__ == "__main__":
    lcdm = solve_lcdm()
    S8_lcdm = 0.811 * np.sqrt((OMEGA_B0 + OMEGA_DM0) / 0.3)
    print(f"LambdaCDM: S8={S8_lcdm:.4f}, w0=-1.000, wa=0.000\n")

    lams = [0.6, 0.9, 1.2, 1.5]
    phi_inits = [1.4, 1.8, 2.2]
    betas = [-0.04, 0.0, 0.04, 0.08]
    results = []

    print(f"{'lam':>5} {'phi_i':>6} {'beta':>6} | {'w0':>7} {'wa':>7} | {'S8':>7} {'dS8(%)':>7} | {'max dD_M(%)':>11}")
    print("-" * 74)
    for lam in lams:
        for phi_i in phi_inits:
            for beta in betas:
                try:
                    res = RelationalCosmology(lam=lam, phi_init=phi_i, beta=beta, delta_neff=0.05).solve()
                    obs = compute_observables(res, lcdm)
                    dS8_pct = (obs["S8"] / S8_lcdm - 1.0) * 100.0
                    results.append((lam, phi_i, beta, obs, dS8_pct))
                    if abs(obs["max_dm_dev_pct"]) < 3.0:
                        print(
                            f"{lam:5.2f} {phi_i:6.2f} {beta:6.2f} | "
                            f"{obs['w0']:7.3f} {obs['wa_cpl']:7.3f} | "
                            f"{obs['S8']:7.4f} {dS8_pct:+7.2f} | "
                            f"{obs['max_dm_dev_pct']:10.3f}%"
                        )
                except Exception:
                    pass

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for beta_val, marker, color in [(-0.04, "v", "tab:green"), (0.0, "o", "tab:blue"), (0.04, "^", "tab:orange"), (0.08, "s", "tab:red")]:
        sub = [r for r in results if abs(r[2] - beta_val) < 1e-6 and r[3]["max_dm_dev_pct"] < 4.0]
        if not sub:
            continue
        axes[0].scatter([r[3]["w0_cpl"] for r in sub], [r[3]["wa_cpl"] for r in sub], marker=marker, color=color, s=55, alpha=0.85, label=rf"$\beta = {beta_val:+.2f}$")
        axes[1].scatter([r[3]["S8"] for r in sub], [r[3]["max_dm_dev_pct"] for r in sub], marker=marker, color=color, s=55, alpha=0.85, label=rf"$\beta = {beta_val:+.2f}$")

    axes[0].scatter([-1.0], [0.0], marker="*", color="black", s=160, zorder=5, label=r"$\Lambda$CDM")
    axes[0].set(xlabel=r"$w_0$ (CPL fit, $z \leq 1$)", ylabel=r"$w_a$ (CPL fit, $z \leq 1$)", title=r"$(w_0, w_a)$ Parameter Space ($\Delta N_{\rm eff}=0.05$)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].axvline(S8_lcdm, color="k", ls="--", lw=1.2, label=rf"$\Lambda$CDM ($S_8={S8_lcdm:.3f}$)")
    axes[1].axvspan(0.755, 0.790, color="gray", alpha=0.18, label="Weak-Lensing $S_8$ Band (~0.76-0.79)")
    axes[1].axhline(1.5, color="r", ls=":", lw=1.0, label="~1.5% BAO/SNe Distance Bound")
    axes[1].set(xlabel=r"$S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$", ylabel=r"$\max_{z \in [0.1, 2]} |\Delta D_M(z) / D_M^{\Lambda\rm CDM}|$ (%)", title=r"$S_8$ Tension vs. Geometric Distance Bound")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/parameter_space_scan.png", dpi=180)
