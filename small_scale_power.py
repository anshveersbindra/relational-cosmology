import numpy as np
from scipy.integrate import trapezoid
import matplotlib.pyplot as plt


def eisenstein_hu_transfer(k, omega_m=0.302, omega_b=0.049, h=0.673):
    """Zero-baryon + baryon Eisenstein & Hu (1998) linear matter transfer function T(k) [k in h/Mpc]."""
    om_h2 = omega_m * h ** 2
    ob_h2 = omega_b * h ** 2
    f_b = omega_b / omega_m
    theta_27 = 2.7255 / 2.7

    s = 44.5 * np.log(9.83 / om_h2) / np.sqrt(1.0 + 10.0 * (ob_h2 ** 0.75))
    alpha_gamma = 1.0 - 0.328 * np.log(431.0 * om_h2) * f_b + 0.38 * np.log(22.3 * om_h2) * (f_b ** 2)
    gamma_eff = omega_m * h * (alpha_gamma + (1.0 - alpha_gamma) / (1.0 + (0.43 * k * s) ** 4))

    q = k * (theta_27 ** 2) / gamma_eff
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * (q ** 2))


def wdm_suppression(k, m_wdm_kev=0.8, omega_wdm=0.04, h=0.673):
    """Viel et al. (2005) warm/light-relic transfer suppression factor."""
    nu = 1.12
    alpha_fs = 0.049 * ((1.0 / m_wdm_kev) ** 1.11) * ((omega_wdm / 0.25) ** 0.11) * ((h / 0.7) ** 1.22)
    return (1.0 + (alpha_fs * k) ** (2.0 * nu)) ** (-5.0 / nu)


def compute_sigma8(k, P_k, R=8.0):
    """Compute sigma(R) via 3D spherical top-hat window [R in Mpc/h]."""
    x = k * R
    W = 3.0 * (np.sin(x) - x * np.cos(x)) / (x ** 3)
    integrand = (k ** 2) * P_k * (W ** 2) / (2.0 * np.pi ** 2)
    return np.sqrt(trapezoid(integrand, k))


if __name__ == "__main__":
    k = np.geomspace(1e-4, 20.0, 2000)
    n_s = 0.965
    omega_m = 0.302
    omega_dm = omega_m - 0.049

    T_cdm = eisenstein_hu_transfer(k, omega_m=omega_m)
    P_cdm_raw = (k ** n_s) * (T_cdm ** 2)
    # Normalize to Planck-like sigma8 = 0.811 for pure CDM
    sig8_raw = compute_sigma8(k, P_cdm_raw)
    norm = (0.811 / sig8_raw) ** 2
    P_cdm = norm * P_cdm_raw
    S8_cdm = 0.811 * np.sqrt(omega_m / 0.3)
    print(f"Pure CDM: sigma8={compute_sigma8(k, P_cdm):.4f}, S8={S8_cdm:.4f}")

    # Multi-sector mixed DM: (1 - f_warm) cold sector + f_warm subdominant warm sector
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    axes[0].loglog(k, P_cdm, "k--", lw=1.6, label=rf"Single-Sector CDM ($S_8={S8_cdm:.3f}$)")
    for f_w, m_kev, col in [(0.05, 0.02, "tab:blue"), (0.08, 0.03, "tab:orange"), (0.12, 0.05, "tab:green")]:
        T_mix = (1.0 - f_w) * T_cdm + f_w * T_cdm * wdm_suppression(k, m_wdm_kev=m_kev, omega_wdm=f_w * omega_dm)
        P_mix = norm * (k ** n_s) * (T_mix ** 2)
        sig8_mix = compute_sigma8(k, P_mix)
        S8_mix = sig8_mix * np.sqrt(omega_m / 0.3)
        print(f"Mixed (f_warm={f_w:.2f}, m={m_kev*1e3:.0f} eV): sigma8={sig8_mix:.4f}, S8={S8_mix:.4f}")
        axes[0].loglog(k, P_mix, color=col, lw=1.8, label=rf"$f_{{\rm warm}}={f_w:.2f}, m={m_kev*1e3:.0f}\,{{\rm eV}}$ ($S_8={S8_mix:.3f}$)")

    axes[0].axvspan(0.02, 0.15, color="gray", alpha=0.15, label="BAO Scales")
    axes[0].set(xlabel=r"Wavenumber $k$ [$h$/Mpc]", ylabel=r"$P(k)$ [$({\rm Mpc}/h)^3$]", title="Multi-Sector Matter Power Spectrum")
    axes[0].set_xlim(1e-3, 15.0)
    axes[0].set_ylim(1e-1, 1e5)
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.3, which="both")

    # Right panel: S8 contours across (f_warm, m_wdm)
    f_grid = np.linspace(0.02, 0.18, 40)
    m_grid = np.linspace(0.015, 0.12, 40)
    S8_map = np.zeros((len(m_grid), len(f_grid)))
    for i, mv in enumerate(m_grid):
        for j, fv in enumerate(f_grid):
            T_m = (1.0 - fv) * T_cdm + fv * T_cdm * wdm_suppression(k, m_wdm_kev=mv, omega_wdm=fv * omega_dm)
            P_m = norm * (k ** n_s) * (T_m ** 2)
            S8_map[i, j] = compute_sigma8(k, P_m) * np.sqrt(omega_m / 0.3)

    cs = axes[1].contourf(f_grid * 100, m_grid * 1e3, S8_map, levels=15, cmap="viridis_r")
    plt.colorbar(cs, ax=axes[1], label=r"$S_8 = \sigma_8 \sqrt{\Omega_m/0.3}$")
    c_wl = axes[1].contour(f_grid * 100, m_grid * 1e3, S8_map, levels=[0.76, 0.78], colors="white", linewidths=1.8, linestyles=["--", "-"])
    axes[1].clabel(c_wl, fmt="%.2f", fontsize=8.5)
    axes[1].set(xlabel=r"Subdominant Light-Sector Fraction $f_{\rm light}$ (%)", ylabel=r"Light-Sector Mass $m_{\rm light}$ [eV]", title=r"Resolving $S_8$ Tension via Multi-Sector DM")

    plt.tight_layout()
    out_path = "/Users/anshveerbindra/Documents/Relational Cosmology/matter_power_S8.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved {out_path}")
