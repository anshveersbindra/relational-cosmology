# Relational Multi-Sector Gravity

**A Single-Metric Origin for Dark Matter, Dark Energy, and Testable Multiverse Bounds**  
**Author:** Anshveer Bindra (2026)

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Direct Preprint Link:** [paper/Relational_Multi_Sector_Gravity_Bindra.pdf](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)

---

## Summary

**Relational Multi-Sector Cosmology** is a single-metric effective field theory in which $N$ distinct, non-identical gauge sectors ($`G_{\text{total}} = \bigotimes_{i=1}^N G_i`$) coexist on a single four-dimensional Lorentzian manifold, replacing $`\mathbb{Z}_2`$ Mirror Matter with indexical symmetry. Starting from a Jordan-frame split modulus $\chi$ with softly broken scale symmetry ($v \neq 0$) and conformal vacuum-energy sequestering, a Weyl transformation yields the Starobinsky/$\alpha$-attractor plateau ($`\lambda_{\text{th}} = \sqrt{2/3}`$). Using the exact `CAMB` Boltzmann solver for a subdominant light dark fermion ($m \approx 8.5\text{--}10.1\,\text{eV}$, $`\Delta N_{\text{eff}} = 0.02\text{--}0.04`$), we verify CMB acoustic-peak consistency ($`\max|\Delta C_\ell^{TT}/C_\ell^{TT}| \le 2.65\%`$) alongside $P(k)$ suppression. In a `CAMB`-calibrated 20-point MCMC ($`\text{ESS} \approx 454`$) combining **Planck 2018 $(R, \ell_A, \Omega_b h^2)$ distance priors**, DESI 2024 VI BAO, BOSS/eBOSS DR16 $`f\sigma_8(z)`$, and DES Y3 $S_8$, Planck pins $\Lambda\text{CDM}$ to $S_8 = 0.8289$ ($`\chi^2 = 39.58`$), whereas the multi-sector model achieves **$`\chi^2_{\min} = 30.67`$** ($`\Delta\chi^2 = -8.91`$, $`\Delta\text{AIC} = -4.91`$, $`\Delta\text{BIC} = -2.92`$) with a $>3\sigma$ preference for $`f_{\text{light}} = 0.083 \pm 0.026`$.

### Key Derived Equations

**Einstein-Frame Relational Potential** (derived slope $`\lambda_{\text{th}} = \sqrt{2/3} \approx 0.8165`$):

$$
V_{\text{rel}}(\phi) = V_0 \left(1 - e^{-\lambda_{\text{th}} \phi / M_{\text{Pl}}}\right)^2, \qquad \lambda_{\text{th}} = \sqrt{\frac{2}{3}}
$$

**Quantized Dark-Sector Coupling Spectrum** ($`\beta_k = 0`$ for conformal $\chi$-locked sectors, clearing Solar System PPN tests; $`\beta_j = 1/\sqrt{6} \approx 0.408`$ for confined sectors):

$$
\beta_j \equiv -M_{\text{Pl}} \frac{d \ln m_j^{\text{E}}}{d\phi} \in \left\lbrace 0, \frac{1}{\sqrt{6}}\right\rbrace, \qquad \beta_{\text{eff}} = \frac{f_{\text{conf}}}{\sqrt{6}}
$$

---

## Empirical Results & Figures

### MCMC Posterior Summary (18 Correlated DESI 2024 VI BAO + BOSS/eBOSS DR16 $`f\sigma_8`$ + Planck CMB-Only Priors)

| Model / Parameter | Result (68% CL) | 95% CL / Notes |
| :--- | :---: | :---: |
| **Refitted LambdaCDM** ($k=2$, 20 pts incl. Planck $R,\ell_A$ + DES Y3) | $\chi^2 = 39.58$ | $`\Omega_{m,0} = 0.3135`$, $`H_0 = 68.08`$, $`S_8 = 0.8289`$ |
| **Free-$`f_{\text{light}}`$ Multi-Sector** ($k=4$, 20 pts) | **$`\chi^2_{\min} = 30.66`$** | **$`\Delta\chi^2 = -8.93`$**, **$`\Delta\text{AIC} = -4.93`$**, **$`\Delta\text{BIC} = -2.93`$** ($\text{ESS} \approx 412$) |
| **Locked-Cascade Multi-Sector** ($k=3$, $`f_{\text{light}} = 2/31`$) | **$`\chi^2_{\min} = 30.97`$** | **$`\Delta\chi^2 = -8.61`$**, **$`\Delta\text{AIC} = -6.61`$**, **$`\Delta\text{BIC} = -5.62`$** ($\text{ESS} \approx 419$) |
| $`\phi_{\text{init}}/M_{\text{Pl}}`$ | $2.88^{+0.74}_{-0.76}$ | $[1.70, 3.94]$ (prior-dominated) |
| $`f_{\text{light}}`$ ($m \approx 8.5\text{--}10\,\text{eV}$) | **$0.082^{+0.028}_{-0.029}$** | $[0.029, 0.131]$ (locked at $2/31 = 0.0645$ in $k=3$) |
| $`\Omega_{m,0}`$ | $0.322^{+0.005}_{-0.005}$ | $[0.312, 0.333]$ |
| $`H_0`$ [km/s/Mpc] | $67.67^{+0.33}_{-0.36}$ | $[66.86, 68.31]$ |

### DESI DR1 BAO & BOSS/eBOSS DR16 $f\sigma_8(z)$ Comparison
![DESI and eBOSS Data Comparison](data_comparison.png)

### Exact CAMB Boltzmann CMB & Matter Power Spectra
![CAMB Boltzmann Spectra](camb_boltzmann_spectra.png)

### Beyond-LambdaCDM Predictions (Cluster Suppression & Dwarf Cores)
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
