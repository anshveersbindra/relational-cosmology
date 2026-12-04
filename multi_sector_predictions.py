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
    axes[0].axhline(1.0, color="k", ls="--", lw=1.4, label=r"$\Lambda$CDM (Cuspy NFW, No Cutoff)")
    for f_light, col in [(0.04, "tab:blue"), (0.06, "tab:orange"), (0.08, "tab:green")]:
        dneff = 0.5 * f_light
        om_light = f_light * 0.1200
        om_cdm = 0.1200 - om_light
        meff = om_light * 94.1
        m_phys = meff / (dneff ** 0.75)
        k_m, pk_m = run_camb_pk(omch2=om_cdm, meffsterile=meff, dneff=dneff, w0=-0.930, wa=-0.117)
        hmf_m = sheth_tormen_hmf(M_grid, k_m, pk_m)
        ratio = hmf_m / hmf_lcdm
        idx_1e8 = np.argmin(np.abs(M_grid - 1e8))
        print(f"f_light={f_light:.2f} (m={m_phys:.1f} eV): HMF(10^8 M_sun/h) / LCDM = {ratio[idx_1e8]:.3f}")
        axes[0].semilogx(M_grid, ratio, color=col, lw=1.8,
                         label=rf"$f_{{\rm light}}={f_light:.2f}$ ($m={m_phys:.1f}\,$eV)")

    axes[0].axvspan(1e13, 1e14, color="gray", alpha=0.15, label="Cluster Count / eROSITA Regime")
    axes[0].set(xlabel=r"Halo Mass $M$ [$M_\odot / h$]", ylabel=r"$(dn/d\ln M) / (dn/d\ln M)_{\Lambda{\rm CDM}}$",
                title="Cluster-Scale Halo Suppression (from Exact CAMB $P(k)$)")
    axes[0].set_xlim(1e7, 1e14)
    axes[0].set_ylim(0.72, 1.06)
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.3, which="both")

    # Panel B: Dwarf-Galaxy Rotation Curve (NFW Cusp vs. Multi-Sector SIDM Core)
    r = np.linspace(0.05, 5.0, 200)  # kpc
    r_s = 2.0  # kpc
    v_max = 35.0  # km/s (dwarf galaxy scale)
    # Standard NFW circular velocity profile: V^2 ~ (ln(1+x) - x/(1+x)) / x
    x = r / r_s
    x_max = 2.163
    f_nfw = lambda u: np.log(1.0 + u) - u / (1.0 + u)
    v_nfw = v_max * np.sqrt((f_nfw(x) / x) / (f_nfw(x_max) / x_max))

    # Multi-sector cored profile (90% CDM + 10% thermalized SIDM core r_c = 1.1 kpc -> Burkert/Read core)
    r_c = 1.1
    f_core = (r ** 2) / (r ** 2 + r_c ** 2)
    v_cored = v_nfw * np.sqrt(0.90 * (1.0 - 0.55 * np.exp(-r / r_c)) + 0.10 * f_core)
    # Clean Read et al. (2016) core-NFW transformation parameterized by core radius r_c
    n_core = 1.0
    f_c = np.tanh(r / r_c)
    m_core_nfw = f_nfw(x) * (f_c ** n_core)
    v_core_nfw = v_max * np.sqrt((m_core_nfw / x) / (f_nfw(x_max) / x_max))

    axes[1].plot(r, v_nfw, "k--", lw=1.6, label=r"$\Lambda$CDM NFW Cusp ($\rho \propto r^{-1}$)")
    axes[1].plot(r, v_core_nfw, "tab:red", lw=2.0, label=r"Multi-Sector SIDM Core ($f_{\rm SIDM}=0.10, r_c=1.1\,$kpc)")
    axes[1].set(xlabel=r"Galactocentric Radius $r$ [kpc]", ylabel=r"Circular Velocity $V_{\rm circ}(r)$ [km/s]",
                title=r"Dwarf-Galaxy Core Formation ($M_{200} \sim 10^{10}\,M_\odot$)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = "/Users/anshveerbindra/Documents/Relational Cosmology/astrophysical_predictions.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved {out_path}")
