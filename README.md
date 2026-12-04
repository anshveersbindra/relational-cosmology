# Relational Multi-Sector Gravity

**A Single-Metric Origin for Dark Matter, Dark Energy, and Testable Multiverse Bounds**  
**Author:** Anshveer Bindra (2026)

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Direct Preprint Link:** [paper/Relational_Multi_Sector_Gravity_Bindra.pdf](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)

---

## Summary

**Relational Multi-Sector Gravity** is a single-metric effective field theory in which $N$ distinct, non-identical gauge sectors ($`G_{\text{total}} = \bigotimes_{i=1}^N G_i`$) coexist on a single four-dimensional Lorentzian manifold, replacing $`\mathbb{Z}_2`$ Mirror Matter with indexical symmetry so that co-located dark sectors can evade Bullet Cluster self-collision, $`\Delta N_{\text{eff}}`$ doubling, and radiative halo collapse when the dominant dark sectors are non-radiative. Starting from a Jordan-frame split modulus $\chi$ with conformal vacuum-energy sequestering, a Weyl transformation to the Einstein frame yields the plateau potential ($`\lambda_{\text{th}} = \sqrt{2/3}`$) and a two-limit coupling benchmark ($`\beta_j \in \lbrace 0, 1/\sqrt{6}\rbrace`$). Confronted against 18 correlated DESI 2024 VI BAO, BOSS/eBOSS DR16 $`f\sigma_8(z)`$, and Planck 2018 TT,TE,EE+lowE data points, the model achieves $`\chi^2_{\min} = 18.58`$ versus refitted $\Lambda\text{CDM}$ $\chi^2 = 19.68$ ($`\Delta\text{AIC} = +2.89`$, $`\Delta\text{BIC} = +4.67`$), demonstrating full consistency with current data while bounding $`\beta_{\text{eff}} < 0.148`$ and $`\Delta N_{\text{eff}} < 0.274`$ ($95\%$ CL).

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
| **Refitted LambdaCDM** ($k=2$) | $\chi^2 = 19.68$ | $`\Omega_{m,0} = 0.2980`$, $`H_0 = 67.23`$ |
| **Weyl Theory** ($k=4$, $`\lambda_{\text{th}} = \sqrt{2/3}`$) | $`\chi^2_{\min} = 18.58`$ | $`\Delta\chi^2 = -1.11`$, $`\Delta\text{AIC} = +2.89`$, $`\Delta\text{BIC} = +4.67`$ |
| $`\beta_{\text{eff}}`$ | $0.081^{+0.051}_{-0.066}$ | $[-0.013, +0.148]$ ($`f_{\text{conf}} \lesssim 0.36`$) |
| $`\Delta N_{\text{eff}}`$ | $0.069^{+0.094}_{-0.049}$ | $< 0.274$ (testable by Simons Obs. / CMB-S4) |
| $`\Omega_{m,0}`$ | $0.295^{+0.014}_{-0.014}$ | $[0.268, 0.324]$ |
| $`H_0`$ [km/s/Mpc] | $67.26^{+0.55}_{-0.67}$ | $[66.01, 68.36]$ |

### DESI DR1 BAO & BOSS/eBOSS DR16 $f\sigma_8(z)$ Comparison
![DESI and eBOSS Data Comparison](data_comparison.png)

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
├── generate_residuals_plot.py                       # Generates data_comparison.png
├── data_comparison.png                              # DESI BAO & eBOSS f*sigma8 comparison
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
