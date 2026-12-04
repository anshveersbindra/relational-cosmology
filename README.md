# Relational Multi-Sector Gravity

**A Single-Metric Origin for Dark Matter, Dark Energy, and Testable Multiverse Bounds**  
**Author:** Anshveer Bindra (2026)

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Direct Preprint Link:** [paper/Relational_Multi_Sector_Gravity_Bindra.pdf](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)

---

## Summary

**Relational Multi-Sector Cosmology** is a single-metric effective field theory in which $N$ distinct, non-identical gauge sectors ($`G_{\text{total}} = \bigotimes_{i=1}^N G_i`$) coexist on a single four-dimensional Lorentzian manifold, replacing $`\mathbb{Z}_2`$ Mirror Matter with indexical symmetry so that co-located dark sectors can evade Bullet Cluster self-collision, $`\Delta N_{\text{eff}}`$ doubling, and radiative halo collapse when the dominant dark sectors are assumed non-radiative. Starting from a Jordan-frame split modulus $\chi$ with softly broken scale symmetry ($v \neq 0$) and conformal vacuum-energy sequestering, a Weyl transformation yields the Starobinsky/$\alpha$-attractor plateau ($`\lambda_{\text{th}} = \sqrt{2/3}`$). Under universal conformal mass alignment ($`\beta_i = 0`$), the model satisfies Solar System PPN bounds and reduces at the background level to plateau quintessence. Confronted against 18 correlated DESI 2024 VI BAO, BOSS/eBOSS DR16 $`f\sigma_8(z)`$, and Planck 2018 CMB-only priors in a high-ESS ($`\text{ESS} \approx 789`$) 3-parameter MCMC ($k=3$), the model achieves $`\chi^2_{\min} = 19.53`$ versus refitted $\Lambda\text{CDM}$ $\chi^2 = 19.68$ ($`\Delta\text{AIC} = +1.85`$, $`\Delta\text{BIC} = +2.74`$).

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
| **Refitted LambdaCDM** ($k=2$, 19 pts incl. DES Y3 $S_8$) | $\chi^2 = 20.30$ | $`\Omega_{m,0} = 0.2906`$, $`H_0 = 67.25`$, $`S_8 = 0.7828`$ |
| **Joint Multi-Sector MCMC** ($k=4$, 19 pts) | $`\chi^2_{\min} = 20.30`$ | $`\Delta\chi^2 = 0.00`$, $`\Delta\text{AIC} = +4.00`$, $`\Delta\text{BIC} = +5.89`$ ($\text{ESS} \approx 395$) |
| $`\phi_{\text{init}}/M_{\text{Pl}}`$ | $2.56^{+0.62}_{-0.62}$ | $[1.61, 3.45]$ (prior-dominated) |
| $`f_{\text{light}}`$ ($m_{\text{light}} = 25\,\text{eV}$) | $0.053^{+0.055}_{-0.037}$ | $[0.003, 0.161]$ (self-consistent $\Delta N_{\text{eff}}$ & $\sigma_8$) |
| $`\Omega_{m,0}`$ | $0.299^{+0.010}_{-0.009}$ | $[0.282, 0.320]$ |
| $`H_0`$ [km/s/Mpc] | $67.21^{+0.54}_{-0.58}$ | $[66.08, 68.32]$ |

### DESI DR1 BAO & BOSS/eBOSS DR16 $f\sigma_8(z)$ Comparison
![DESI and eBOSS Data Comparison](data_comparison.png)

### Multi-Sector $P(k)$ Suppression & $S_8$ Tension Resolution
![Multi-Sector Power Spectrum and S8](matter_power_S8.png)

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
├── mcmc_fit.py                                      # emcee MCMC fit to DESI + eBOSS + Planck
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
