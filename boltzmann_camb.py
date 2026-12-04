import numpy as np
import camb
import matplotlib.pyplot as plt


def run_camb(omch2=0.1200, meffsterile=0.0, dneff=0.0, w0=-1.0, wa=0.0, H0=67.4):
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=H0,
        ombh2=0.02237,
        omch2=omch2,
        mnu=0.06,
        nnu=3.044 + dneff,
        meffsterile=meffsterile,
        omk=0.0,
        tau=0.0544,
    )
    pars.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    pars.InitPower.set_params(As=2.1e-9, ns=0.9649)
    pars.set_for_lmax(2500, lens_potential_accuracy=1)
    pars.set_matter_power(redshifts=[0.0, 0.51, 0.93], kmax=5.0)

    res = camb.get_results(pars)
    cl_tt = res.get_cmb_power_spectra(pars, CMB_unit="muK")["total"][:, 0]
    kh, z_out, pk = res.get_matter_power_spectrum(minkh=1e-4, maxkh=5.0, npoints=300)
    s8 = res.get_sigma8_0()
    fs8 = res.get_fsigma8()
    r_d = res.get_derived_params()["rdrag"]
    om_m = (0.02237 + omch2 + (0.06 + meffsterile) / 94.1) / ((H0 / 100.0) ** 2)
    S8 = s8 * np.sqrt(om_m / 0.3)
    return {"ell": np.arange(len(cl_tt)), "cl_tt": cl_tt, "k": kh, "pk0": pk[0], "sigma8": s8, "S8": S8, "fs8": fs8, "r_d": r_d}


if __name__ == "__main__":
    lcdm = run_camb(omch2=0.1200, meffsterile=0.0, dneff=0.0, w0=-1.0, wa=0.0)
    print(f"CAMB LCDM      : sigma8={lcdm['sigma8']:.4f}, S8={lcdm['S8']:.4f}, r_d={lcdm['r_d']:.2f} Mpc")

    weyl_0 = run_camb(omch2=0.1200, meffsterile=0.0, dneff=0.0, w0=-0.930, wa=-0.117)
    dcl_0 = np.max(np.abs(weyl_0["cl_tt"][30:2000] / lcdm["cl_tt"][30:2000] - 1.0)) * 100.0
    print(f"CAMB Weyl (f=0): sigma8={weyl_0['sigma8']:.4f}, S8={weyl_0['S8']:.4f}, r_d={weyl_0['r_d']:.2f} Mpc, max|dCl/Cl|={dcl_0:.2f}%")

    f_grid = np.linspace(0.0, 0.14, 15)
    omh2_grid = np.linspace(0.132, 0.156, 7)
    s8_mat = np.zeros((len(omh2_grid), len(f_grid)))
    dneff_grid = 0.5 * f_grid

    for i, omh2 in enumerate(omh2_grid):
        om_dm_h2 = omh2 - 0.02236 - 0.06 / 94.1
        for j, f_light in enumerate(f_grid):
            om_light = f_light * om_dm_h2
            om_cdm = om_dm_h2 - om_light
            dneff = 0.5 * f_light
            meff = om_light * 94.1
            m_ij = run_camb(omch2=om_cdm, meffsterile=meff, dneff=dneff, w0=-0.930, wa=-0.117)
            s8_mat[i, j] = m_ij["sigma8"]

    # Also evaluate exact spectrum plots at Planck omh2 = 0.1430 (omch2_tot = 0.1200)
    supp_grid = np.ones_like(f_grid)
    s8_grid = np.zeros_like(f_grid)
    models = {}
    for i, f_light in enumerate(f_grid):
        if f_light == 0.0:
            s8_grid[i] = weyl_0["S8"]
            continue
        dneff = 0.5 * f_light
        om_light = f_light * 0.1200
        om_cdm = 0.1200 - om_light
        meff = om_light * 94.1
        m_phys = meff / (dneff ** 0.75)
        m = run_camb(omch2=om_cdm, meffsterile=meff, dneff=dneff, w0=-0.930, wa=-0.117)
        supp_grid[i] = m["sigma8"] / weyl_0["sigma8"]
        s8_grid[i] = m["S8"]
        if round(f_light, 2) in (0.04, 0.06, 0.08):
            models[round(f_light, 2)] = (m, m_phys, dneff)
            dcl = np.max(np.abs(m["cl_tt"][30:2000] / lcdm["cl_tt"][30:2000] - 1.0)) * 100.0
            print(f"CAMB Multi (f={f_light:.2f}, m={m_phys:.1f} eV, dNeff={dneff:.3f}): sigma8={m['sigma8']:.4f}, S8={m['S8']:.4f}, r_d={m['r_d']:.2f} Mpc, max|dCl/Cl|={dcl:.2f}%")

    np.savez("/Users/anshveerbindra/Documents/Relational Cosmology/camb_suppression_table.npz",
             f_grid=f_grid, omh2_grid=omh2_grid, s8_mat=s8_mat, supp_grid=supp_grid, dneff_grid=dneff_grid, s8_grid=s8_grid)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ell = lcdm["ell"][30:2000]
    axes[0].plot(ell, (weyl_0["cl_tt"][30:2000] / lcdm["cl_tt"][30:2000] - 1.0) * 100.0, "k--", lw=1.4, label=r"Weyl DE ($f_{\rm light}=0$)")
    for f_val, col in [(0.04, "tab:blue"), (0.06, "tab:orange"), (0.08, "tab:green")]:
        m, m_phys, dneff = models[f_val]
        axes[0].plot(ell, (m["cl_tt"][30:2000] / lcdm["cl_tt"][30:2000] - 1.0) * 100.0, color=col, lw=1.6,
                     label=rf"$f_{{\rm light}}={f_val:.2f}$ ($m={m_phys:.1f}\,$eV, $\Delta N_{{\rm eff}}={dneff:.2f}$)")
    axes[0].axhline(0.0, color="gray", lw=0.8)
    axes[0].set(xlabel=r"Multipole $\ell$", ylabel=r"$\Delta C_\ell^{TT} / C_\ell^{TT,\Lambda{\rm CDM}}$ (%)",
                title="Exact CAMB CMB Temperature Spectrum Residuals")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.3)

    k = lcdm["k"]
    axes[1].loglog(k, lcdm["pk0"], "k--", lw=1.5, label=rf"$\Lambda$CDM ($S_8={lcdm['S8']:.3f}$)")
    for f_val, col in [(0.04, "tab:blue"), (0.06, "tab:orange"), (0.08, "tab:green")]:
        m, m_phys, _ = models[f_val]
        axes[1].loglog(k, m["pk0"], color=col, lw=1.7, label=rf"$f_{{\rm light}}={f_val:.2f}$ ($S_8={m['S8']:.3f}$)")
    axes[1].axvspan(0.02, 0.15, color="gray", alpha=0.15, label="BAO Scales")
    axes[1].set(xlabel=r"Wavenumber $k$ [$h$/Mpc]", ylabel=r"$P(k)$ [$({\rm Mpc}/h)^3$]",
                title="Exact CAMB Linear Matter Power Spectrum")
    axes[1].set_xlim(1e-3, 5.0)
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/camb_boltzmann_spectra.png", dpi=180)
    print("Saved camb_boltzmann_spectra.png and camb_suppression_table.npz")
