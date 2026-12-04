import numpy as np
from scipy.integrate import trapezoid
import matplotlib.pyplot as plt
import camb


def run_camb_pk(omch2=0.1200, meffsterile=0.0, dneff=0.0, w0=-1.0, wa=0.0):
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=67.4, ombh2=0.02237, omch2=omch2, mnu=0.06, nnu=3.044 + dneff, meffsterile=meffsterile)
    pars.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    pars.InitPower.set_params(As=2.1e-9, ns=0.9649)
    pars.set_matter_power(redshifts=[0.0], kmax=50.0)
    res = camb.get_results(pars)
    kh, _, pk = res.get_matter_power_spectrum(minkh=1e-4, maxkh=50.0, npoints=500)
    return kh, pk[0]


def sigma_M(M_grid, k, pk, rho_m0):
    """Compute RMS linear density variance sigma(M) from exact CAMB P(k)."""
    R_grid = (3.0 * M_grid / (4.0 * np.pi * rho_m0)) ** (1.0 / 3.0)
    sig = np.zeros_like(M_grid)
    for i, R in enumerate(R_grid):
        x = k * R
        W = 3.0 * (np.sin(x) - x * np.cos(x)) / (x ** 3)
        sig[i] = np.sqrt(trapezoid((k ** 2) * pk * (W ** 2) / (2.0 * np.pi ** 2), k))
    return sig


def sheth_tormen_hmf(M_grid, k, pk, omega_m=0.30, h=0.674):
    """Sheth-Tormen (1999) halo mass function dn / d(ln M) [(Mpc/h)^-3]."""
    rho_crit_0 = 2.775366e11  # h^2 M_sun / Mpc^3 -> in h-units: (M_sun/h) / (Mpc/h)^3
    rho_m0 = omega_m * rho_crit_0
    sig = sigma_M(M_grid, k, pk, rho_m0)
    dlnsig_dlnM = np.gradient(np.log(sig), np.log(M_grid))

    delta_c = 1.686
    a_st, p_st, A_st = 0.707, 0.3, 0.3222
    nu = (delta_c / sig) ** 2
    nu_p = a_st * nu
    f_st = A_st * np.sqrt(2.0 * nu_p / np.pi) * (1.0 + nu_p ** (-p_st)) * np.exp(-0.5 * nu_p)
    return (rho_m0 / M_grid) * np.abs(dlnsig_dlnM) * f_st


if __name__ == "__main__":
    k_l, pk_l = run_camb_pk(omch2=0.1200, meffsterile=0.0, dneff=0.0, w0=-1.0, wa=0.0)
    M_grid = np.geomspace(1e7, 1e14, 100)
    hmf_lcdm = sheth_tormen_hmf(M_grid, k_l, pk_l)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # Panel A: Exact CAMB-derived Halo Mass Function Ratio
    axes[0].axhline(1.0, color="k", ls="--", lw=1.4, label=r"$\Lambda$CDM (No Free-Streaming Cutoff)")
    pk_ratios = []
    for f_light, lbl_f, col in [
        (0.04, "0.04", "tab:blue"),
        (2.0 / 31.0, "2/31 (0.065)", "tab:orange"),
        (0.08, "0.08", "tab:green"),
    ]:
        dneff = 0.5 * f_light
        om_light = f_light * 0.1200
        om_cdm = 0.1200 - om_light
        meff = om_light * 94.1
        m_phys = meff / (dneff ** 0.75)
        k_m, pk_m = run_camb_pk(omch2=om_cdm, meffsterile=meff, dneff=dneff, w0=-0.930, wa=-0.117)
        hmf_m = sheth_tormen_hmf(M_grid, k_m, pk_m)
        ratio = hmf_m / hmf_lcdm
        idx_1e13 = np.argmin(np.abs(M_grid - 1e13))
        idx_1e14 = np.argmin(np.abs(M_grid - 1e14))
        print(f"f_light={f_light:.4f} (m={m_phys:.1f} eV, meff={meff:.2f} eV): HMF suppression at 1e13={1-ratio[idx_1e13]:.1%}, at 1e14={1-ratio[idx_1e14]:.1%}")
        axes[0].semilogx(M_grid, ratio, color=col, lw=1.8,
                         label=rf"$f_{{\rm light}}={lbl_f}$ ($m={m_phys:.1f}\,$eV)")
        pk_ratios.append((k_m, pk_m / pk_l, lbl_f, m_phys, col))

    axes[0].axvspan(1e13, 1e14, color="gray", alpha=0.15, label="Cluster Count / eROSITA Regime")
    axes[0].set(xlabel=r"Halo Mass $M$ [$M_\odot / h$]", ylabel=r"$(dn/d\ln M) / (dn/d\ln M)_{\Lambda{\rm CDM}}$",
                title="Cluster-Scale Halo Suppression (Exact CAMB $P(k)$)")
    axes[0].set_xlim(1e7, 1e14)
    axes[0].set_ylim(0.70, 1.06)
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.3, which="both")

    # Panel B: Exact CAMB Linear Matter Power Suppression Ratio P(k) / P_LCDM(k)
    axes[1].axhline(1.0, color="k", ls="--", lw=1.4, label=r"$\Lambda$CDM Baseline")
    for k_m, pk_rat, lbl_f, m_phys, col in pk_ratios:
        axes[1].semilogx(k_m, pk_rat, color=col, lw=1.8,
                         label=rf"$f_{{\rm light}}={lbl_f}$ ($m={m_phys:.1f}\,$eV)")
    axes[1].axvspan(0.1, 1.0, color="gray", alpha=0.15, label=r"$S_8$ / Weak-Lensing Sensitivity")
    axes[1].set(xlabel=r"Wavenumber $k$ [$h$/Mpc]", ylabel=r"$P(k) / P_{\Lambda{\rm CDM}}(k)$",
                title=r"Free-Streaming Power Suppression (Exact CAMB)")
    axes[1].set_xlim(1e-3, 10.0)
    axes[1].set_ylim(0.55, 1.05)
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3, which="both")

    plt.tight_layout()
    out_path = "/Users/anshveerbindra/Documents/Relational Cosmology/astrophysical_predictions.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved {out_path}")
