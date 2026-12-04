# Relational Multi-Sector Gravity

**A Single-Metric Origin for Dark Matter, Dark Energy, and Testable Multiverse Bounds**  
**Author:** Anshveer Bindra (2026)

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Direct Preprint Link:** [paper/Relational_Multi_Sector_Gravity_Bindra.pdf](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)

---

## Summary

**Relational Multi-Sector Cosmology** is a single-metric effective field theory in which $N$ distinct, non-identical gauge sectors ($`G_{\text{total}} = \bigotimes_{i=1}^N G_i`$) coexist on a single four-dimensional Lorentzian manifold, replacing $`\mathbb{Z}_2`$ Mirror Matter with indexical symmetry. Starting from a Jordan-frame split modulus $\chi$ with softly broken scale symmetry ($v \neq 0$) and conformal vacuum-energy sequestering, a Weyl transformation yields the Starobinsky/$\alpha$-attractor plateau ($`\lambda_{\text{th}} = \sqrt{2/3}`$). In a 22-point $A_s$-normalized, `CAMB`-calibrated MCMC combining **Planck 2018 $(R, \ell_A, \Omega_b h^2)$ distance priors**, **DESI DR2 (2025) BAO**, BOSS/eBOSS DR16 $`f\sigma_8(z)`$, and weak-lensing $S_8$, any preference for a subdominant eV-scale hidden fermion exists *only* when low-$S_8$ data are included: without an $S_8$ prior (21 points), the light sector is unneeded ($`\Delta\chi^2 = +0.86`$, $`\Delta\text{BIC} = +3.91`$), and quintessence rolling contributes negligibly ($`\Lambda\text{CDM}+f_{\text{light}}`$ gives $`\chi^2 = 44.16`$ vs.\ $44.20$). With DES Y3 $S_8$, free-$`f_{\text{light}}`$ ($k=4$) achieves **$`\chi^2_{\min} = 44.20`$** vs.\ $\Lambda\text{CDM}$ $64.08$ ($`\Delta\text{BIC} = -13.70`$), and the discrete $q=1/2$ benchmark ($`f_{\text{light}} = 2/31`$, $`m_{\text{eff}} = 0.73\,\text{eV}`$, $`\Delta N_{\text{eff}} = 0.032`$) yields **$`\chi^2_{\min} = 48.67`$** ($`\Delta\text{BIC} = -12.33`$ DES Y3, $`-2.88`$ KiDS-Legacy) while suppressing CMB lensing $`C_\ell^{\phi\phi}`$ by $13.6\%$ (in tension with Planck's $`m_{\text{eff}}^{\text{sterile}} < 0.65\,\text{eV}`$ limit).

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

### MCMC Posterior Summary (22-Point Joint Fit: Planck $(R,\ell_A,\Omega_b h^2)$ + 13 DESI DR2 BAO + 5 BOSS/eBOSS $f\sigma_8$ + DES Y3 $S_8$)

| Model / Parameter | Result (68% CL) | 95% CL / Notes |
| :--- | :---: | :---: |
| **Refitted LambdaCDM** ($k=2$, 22 pts) | $\chi^2 = 64.08$ | $`\Omega_{m,0} = 0.3196`$, $`H_0 = 67.66`$, $`S_8 = 0.8520`$ |
| **$\Lambda$CDM + $`f_{\text{light}}`$** ($k=3$, no $`\phi_{\text{init}}`$) | **$`\chi^2_{\min} = 44.16`$** | **$`\Delta\chi^2 = -19.92`$**, **$`\Delta\text{AIC} = -17.92`$**, **$`\Delta\text{BIC} = -16.83`$** |
| **Free-$`f_{\text{light}}`$ Multi-Sector** ($k=4$, 22 pts) | **$`\chi^2_{\min} = 44.20`$** | **$`\Delta\chi^2 = -19.88`$**, **$`\Delta\text{AIC} = -15.88`$**, **$`\Delta\text{BIC} = -13.70`$** ($\text{ESS} \approx 707$, $\hat{R} \le 1.044$) |
| **Discrete $q=1/2$ Benchmark** ($k=3$, $`f_{\text{light}} = 2/31`$) | **$`\chi^2_{\min} = 48.67`$** | **$`\Delta\chi^2 = -15.42`$**, **$`\Delta\text{AIC} = -13.42`$**, **$`\Delta\text{BIC} = -12.33`$** ($\text{ESS} \approx 834$, $\hat{R} \le 1.038$) |
| $`\phi_{\text{init}}/M_{\text{Pl}}`$ | $2.99^{+0.70}_{-0.84}$ | $[1.64, 3.95]$ (prior-dominated) |
| $`f_{\text{light}}`$ ($m \approx 8.5\text{--}11\,\text{eV}$) | **$0.113^{+0.019}_{-0.024}$** | $[0.064, 0.139]$ (fixed at $2/31 = 0.0645$ in $k=3$) |
| $`\Omega_{m,0}`$ | $0.3267^{+0.0042}_{-0.0038}$ | $[0.3196, 0.3353]$ |
| $`H_0`$ [km/s/Mpc] | $67.43^{+0.25}_{-0.30}$ | $[66.63, 67.90]$ |

### DESI DR2 (2025) BAO & BOSS/eBOSS DR16 $f\sigma_8(z)$ Comparison
![DESI and eBOSS Data Comparison](data_comparison.png)

### Exact CAMB Boltzmann CMB Temperature, Lensing, & Matter Power Spectra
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
