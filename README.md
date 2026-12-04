# Relational Multi-Sector Gravity

**A Single-Metric Origin for Dark Matter, Dark Energy, and Testable Multiverse Bounds**  
**Author:** Anshveer Bindra (2026)

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Direct Preprint Link:** [paper/Relational_Multi_Sector_Gravity_Bindra.pdf](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)

---

## Summary

**Relational Multi-Sector Cosmology** is a single-metric effective field theory in which $N$ distinct, non-identical gauge sectors ($`G_{\text{total}} = \bigotimes_{i=1}^N G_i`$) coexist on a single four-dimensional Lorentzian manifold, replacing $`\mathbb{Z}_2`$ Mirror Matter with indexical symmetry. Starting from a Jordan-frame split modulus $\chi$ with softly broken scale symmetry ($v \neq 0$) and conformal vacuum-energy sequestering, a Weyl transformation yields the Starobinsky/$\alpha$-attractor plateau ($`\lambda_{\text{th}} = \sqrt{2/3}`$). Using the exact `CAMB` Boltzmann solver for a subdominant light dark fermion ($m \approx 8.5\text{--}10.1\,\text{eV}$, $`\Delta N_{\text{eff}} = 0.02\text{--}0.04`$), we show CMB acoustic-peak consistency ($`\max|\Delta C_\ell^{TT}/C_\ell^{TT}| \le 2.65\%`$ over $`\ell \in [30, 2000]`$) alongside small-scale $P(k)$ suppression. In a self-consistent $A_s$-normalized, `CAMB`-calibrated 20-point MCMC combining **Planck 2018 $(R, \ell_A, \Omega_b h^2)$ distance priors**, DESI 2024 VI BAO, BOSS/eBOSS DR16 $`f\sigma_8(z)`$, and DES Y3 $S_8$, Planck pins $\Lambda\text{CDM}$ to $S_8 = 0.8354$ ($`\chi^2 = 43.43`$), whereas the free-$`f_{\text{light}}`$ model achieves **$`\chi^2_{\min} = 30.68`$** ($`\Delta\chi^2 = -12.75`$, $`\Delta\text{AIC} = -8.75`$, $`\Delta\text{BIC} = -6.76`$, $`f_{\text{light}} = 0.099 \pm 0.025`$) and the discrete $q=1/2$ benchmark ($`f_{\text{light}} = 2/31`$) achieves **$`\chi^2_{\min} = 32.57`$** ($`\Delta\text{AIC} = -8.86`$, $`\Delta\text{BIC} = -7.86`$). This preference is driven by DES Y3 $S_8$ and vanishes under KiDS-Legacy ($`\Delta\text{BIC} = +0.10`$).

### Key Derived Equations

**Einstein-Frame Relational Potential** (derived slope $`\lambda_{\text{th}} = \sqrt{2/3} \approx 0.8165`$):

$$
V_{\text{rel}}(\phi) = V_0 \left(1 - e^{-\lambda_{\text{th}} \phi / M_{\text{Pl}}}\right)^2, \qquad \lambda_{\text{th}} = \sqrt{\frac{2}{3}}
$$

**Universal Conformal Mass Alignment** ($`\beta_i = 0`$ across all $\chi$-locked sectors, clearing Solar System PPN bounds):

$$
m_i^{\text{E}}(\phi) = \frac{y_i \chi}{\Omega(\chi)} \xrightarrow{\xi \gg 1} \frac{y_i M_{\text{Pl}}}{\sqrt{\xi}} = \text{const} \implies \beta_i = 0 \quad \forall i
$$

---

## Empirical Results & Figures

### MCMC Posterior Summary (20-Point Joint Fit: Planck $(R,\ell_A,\Omega_b h^2)$ + 11 DESI 2024 VI BAO + 5 BOSS/eBOSS $f\sigma_8$ + DES Y3 $S_8$)

| Model / Parameter | Result (68% CL) | 95% CL / Notes |
| :--- | :---: | :---: |
| **Refitted LambdaCDM** ($k=2$, 20 pts) | $\chi^2 = 43.43$ | $`\Omega_{m,0} = 0.3116`$, $`H_0 = 68.20`$, $`S_8 = 0.8354`$ |
| **Free-$`f_{\text{light}}`$ Multi-Sector** ($k=4$, 20 pts) | **$`\chi^2_{\min} = 30.68`$** | **$`\Delta\chi^2 = -12.75`$**, **$`\Delta\text{AIC} = -8.75`$**, **$`\Delta\text{BIC} = -6.76`$** ($\text{ESS} \approx 379$) |
| **Discrete $q=1/2$ Benchmark** ($k=3$, $`f_{\text{light}} = 2/31`$) | **$`\chi^2_{\min} = 32.57`$** | **$`\Delta\chi^2 = -10.86`$**, **$`\Delta\text{AIC} = -8.86`$**, **$`\Delta\text{BIC} = -7.86`$** ($\text{ESS} \approx 463$) |
| $`\phi_{\text{init}}/M_{\text{Pl}}`$ | $2.94^{+0.73}_{-0.84}$ | $[1.61, 3.95]$ (prior-dominated) |
| $`f_{\text{light}}`$ ($m \approx 8.5\text{--}10\,\text{eV}$) | **$0.099^{+0.025}_{-0.026}$** | $[0.048, 0.137]$ (fixed at $2/31 = 0.0645$ in $k=3$) |
| $`\Omega_{m,0}`$ | $0.3215^{+0.0050}_{-0.0051}$ | $[0.3117, 0.3326]$ |
| $`H_0`$ [km/s/Mpc] | $67.75^{+0.33}_{-0.38}$ | $[66.83, 68.37]$ |

### DESI DR1 BAO & BOSS/eBOSS DR16 $f\sigma_8(z)$ Comparison
![DESI and eBOSS Data Comparison](data_comparison.png)

### Exact CAMB Boltzmann CMB & Matter Power Spectra
![CAMB Boltzmann Spectra](camb_boltzmann_spectra.png)

### Cluster-Scale Halo Mass Function & Linear Power Suppression (Exact CAMB)
![Astrophysical Predictions](astrophysical_predictions.png)

### 4D MCMC Posterior Contours
![MCMC Corner Plot](mcmc_corner.png)

---

## Repository Map

```text
.
├── paper/
│   └── Relational_Multi_Sector_Gravity_Bindra.pdf   # Compiled 8-page PRD preprint
├── paper.tex                                        # Full revtex4-2 LaTeX manuscript
├── references.bib                                   # BibTeX bibliography
├── toy_model.py                                     # FLRW background + linear growth solver
├── parameter_scan.py                                # (w0, wa) and (S8, dDM) parameter scan
├── boltzmann_camb.py                                # Exact CAMB CMB + P(k) Boltzmann solver
├── multi_sector_predictions.py                      # CAMB HMF cluster suppression & dwarf core solver
├── astrophysical_predictions.png                    # Cluster-count suppression & dwarf cores
├── small_scale_power.py                             # Multi-sector P(k) & S8 contour solver
├── generate_residuals_plot.py                       # Generates data_comparison.png
├── data_comparison.png                              # DESI BAO & eBOSS f*sigma8 comparison
├── matter_power_S8.png                              # Multi-sector P(k) & S8 contours
├── mcmc_corner.png                                  # MCMC posterior contours
├── parameter_space_scan.png                         # (w0, wa) & S8 parameter space
├── relational_cosmology_predictions.png             # Background & NEC diagnostics
├── requirements.txt                                 # Python dependencies
└── LICENSE                                          # MIT License
```

---

## Quickstart & Reproducibility

Install dependencies:
```bash
pip install -r requirements.txt
```

Reproduce all figures and MCMC bounds:
```bash
python3 toy_model.py
python3 parameter_scan.py
python3 mcmc_fit.py
python3 small_scale_power.py
python3 generate_residuals_plot.py
```

---

## Citation

```bibtex
@unpublished{Bindra2026Relational,
  author = {Bindra, Anshveer},
  title  = {Relational Multi-Sector Gravity: A Single-Metric Origin for Dark Matter, Dark Energy, and Testable Multiverse Bounds},
  year   = {2026},
  note   = {Preprint}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
