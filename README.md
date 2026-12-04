# Relational Multi-Sector Gravity

**A Single-Metric Origin for Dark Matter, Dark Energy, and Testable Multiverse Bounds**  
**Author:** Anshveer Bindra (2026)

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Direct Preprint Link:** [paper/Relational_Multi_Sector_Gravity_Bindra.pdf](paper/Relational_Multi_Sector_Gravity_Bindra.pdf)

---

## Summary

**Relational Multi-Sector Gravity** is a single-metric effective field theory in which $N$ distinct, non-identical gauge sectors ($G_{\text{total}} = \bigotimes_{i=1}^N G_i$) coexist on a single four-dimensional Lorentzian manifold $(\mathcal{M}, \hat{g}_{\mu\nu})$, replacing $\mathbb{Z}_2$ Mirror Matter with indexical symmetry so that co-located dark sectors naturally evade Bullet Cluster self-collision, $\Delta N_{\text{eff}}$ doubling, and radiative halo collapse. Starting from a renormalizable Jordan-frame split modulus $\chi$ with conformal vacuum-energy sequestering, a Weyl transformation to the Einstein frame uniquely derives the dark-energy plateau potential and a quantized spectrum of dark-sector couplings. Confronted against 18 DESI 2024 DR1 BAO, BOSS/eBOSS DR16 $f\sigma_8(z)$, and Planck 2018 data points, the zero-free-slope theory benchmark ($\lambda_{\text{th}} = \sqrt{2/3}$) achieves $\chi^2 = 24.67$ (vs. $\chi^2_{\Lambda\text{CDM}} = 26.37$) and naturally explains DESI's dynamical dark energy signal ($w_0 > -1, w_a < 0$) and apparent phantom crossing without violating the Null Energy Condition.

### Key Derived Equations

* **Einstein-Frame Relational Potential (Derived Slope $\lambda_{\text{th}} = \sqrt{2/3}$):**
  $$V_{\text{rel}}(\phi) = V_0 \left(1 - e^{-\lambda_{\text{th}} \frac{\phi}{M_{\text{Pl}}}}\right)^2, \qquad \lambda_{\text{th}} = \sqrt{\frac{2}{3}} \approx 0.8165$$

* **Quantized Dark-Sector Coupling Spectrum:**
  $$\beta_j \equiv -M_{\text{Pl}} \frac{d \ln m_j^{\text{E}}}{d\phi} \in \left\{0, \; \frac{1}{\sqrt{6}}\right\}, \qquad \beta_{\text{eff}} = \frac{f_{\text{conf}}}{\sqrt{6}}$$
  *(Conformal $\chi$-locked sectors have $\beta_k = 0$, automatically clearing Solar System PPN and Equivalence Principle tests; confined sectors have $\beta_j = 1/\sqrt{6} \approx 0.408$.)*

---

## Empirical Results & Figures

### MCMC Posterior Summary (18 DESI DR1 BAO + BOSS/eBOSS DR16 $f\sigma_8$ + Planck 2018 Priors)

| Model / Parameter | Result ($68\%$ CL) | $95\%$ CL / Notes |
| :--- | :---: | :---: |
| **$\Lambda$CDM Baseline** | $\chi^2 = 26.37$ | $w_0 = -1.000,\; w_a = 0.000$ |
| **Weyl Theory Benchmark ($\lambda_{\text{th}} = \sqrt{2/3}, \beta_{\text{eff}} = 0$)** | **$\chi^2 = 24.67$** | $w_0 = -0.927,\; w_a = -0.117,\; S_8 = 0.8206$ |
| **MCMC Best Fit ($\chi^2_{\min} = 23.57$)** | $\Delta\chi^2 = -2.80$ | $16$ walkers $\times$ $300$ steps (`3,200` samples) |
| $\lambda$ | $1.13^{+0.77}_{-0.78}$ | $[0.11,\, 2.16]$ |
| $\beta_{\text{eff}}$ | $0.037^{+0.050}_{-0.060}$ | $[-0.052,\, +0.117]$ ($\implies f_{\text{conf}} \lesssim 0.25$) |
| $\Delta N_{\text{eff}}$ | $0.059^{+0.057}_{-0.040}$ | $< 0.212$ (testable by Simons Obs. / CMB-S4) |
| $H_0\;[\text{km s}^{-1}\text{Mpc}^{-1}]$ | $67.21^{+0.43}_{-0.44}$ | $[66.36,\, 68.32]$ |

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
