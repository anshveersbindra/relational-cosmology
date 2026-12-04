import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt

H0_LCDM = 67.4
OMEGA_B0 = 0.049
OMEGA_DM0 = 0.264
OMEGA_GAMMA0 = 5.38e-5
N_EFF_STD = 3.044


def omega_rad_total(delta_neff=0.0):
    neff = N_EFF_STD + delta_neff
    return OMEGA_GAMMA0 * (1.0 + (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0) * neff)


class RelationalCosmology:
    """Single-metric multi-sector cosmology with V_rel(phi) = V0 * (1 - exp(-lam * phi))^2."""

    def __init__(self, lam=np.sqrt(2.0 / 3.0), phi_init=1.6, beta=0.0, delta_neff=0.0):
        self.lam = lam
        self.phi_init = phi_init
        self.beta = beta
        self.delta_neff = delta_neff
        self.omega_r0 = omega_rad_total(delta_neff)
        self.V0 = self._calibrate_V0()

    def V_rel(self, phi, V0):
        return V0 * (1.0 - np.exp(-self.lam * phi)) ** 2

    def dV_dphi(self, phi, V0):
        e = np.exp(-self.lam * phi)
        return 2.0 * V0 * self.lam * e * (1.0 - e)

    def _integrate_background(self, V0, N_start=-7.0, N_end=0.0, n_pts=800):
        def ode(N, y):
            phi, dphi = y
            rho_obs = OMEGA_B0 * np.exp(-3.0 * N)
            rho_dark = OMEGA_DM0 * np.exp(-3.0 * N - self.beta * (phi - self.phi_ref))
            rho_r = self.omega_r0 * np.exp(-4.0 * N)
            V = self.V_rel(phi, V0)
            dV = self.dV_dphi(phi, V0)

            denom = max(1.0 - dphi ** 2 / 6.0, 0.05)
            E2 = (rho_obs + rho_dark + rho_r + V) / denom
            dE_over_E = -1.5 * (rho_obs + rho_dark + (4.0 / 3.0) * rho_r + E2 * dphi ** 2 / 3.0) / E2
            ddphi = -(3.0 + dE_over_E) * dphi + (3.0 / E2) * (self.beta * rho_dark - dV)
            return [dphi, ddphi]

        N_eval = np.linspace(N_start, N_end, n_pts)
        return solve_ivp(ode, [N_start, N_end], [self.phi_init, 0.0], t_eval=N_eval, rtol=1e-8, atol=1e-10)

    def _calibrate_V0(self):
        self.phi_ref = self.phi_init
        V0_guess = 0.687 / max((1.0 - np.exp(-self.lam * self.phi_init)) ** 2, 1e-6)
        n_passes = 3 if self.beta != 0 else 1

        for _ in range(n_passes):
            def residual(V0):
                sol = self._integrate_background(V0, n_pts=200)
                phi0, dphi0 = sol.y[0, -1], sol.y[1, -1]
                rho_dark = OMEGA_DM0 * np.exp(-self.beta * (phi0 - self.phi_ref))
                V = self.V_rel(phi0, V0)
                E2 = (OMEGA_B0 + rho_dark + self.omega_r0 + V) / (1.0 - dphi0 ** 2 / 6.0)
                return E2 - 1.0

            V0_opt = brentq(residual, 0.1 * V0_guess, 10.0 * V0_guess, xtol=1e-6)
            sol = self._integrate_background(V0_opt, n_pts=200)
            self.phi_ref = sol.y[0, -1]
        return V0_opt

    def solve(self, N_start=-7.0, n_pts=1000):
        sol_bg = self._integrate_background(self.V0, N_start=N_start, N_end=0.0, n_pts=n_pts)
        N, phi, dphi = sol_bg.t, sol_bg.y[0], sol_bg.y[1]

        rho_obs = OMEGA_B0 * np.exp(-3.0 * N)
        rho_dark = OMEGA_DM0 * np.exp(-3.0 * N - self.beta * (phi - self.phi_ref))
        rho_r = self.omega_r0 * np.exp(-4.0 * N)
        V = self.V_rel(phi, self.V0)

        E2 = (rho_obs + rho_dark + rho_r + V) / (1.0 - dphi ** 2 / 6.0)
        E = np.sqrt(E2)
        rho_phi = E2 * dphi ** 2 / 6.0 + V
        p_phi = E2 * dphi ** 2 / 6.0 - V
        w_phi = p_phi / rho_phi

        N_pert_start = -4.6
        mask = N >= N_pert_start
        N_p = N[mask]

        def growth_ode(N_val, y):
            do, ddo, dd, ddd = y
            ph = np.interp(N_val, N, phi)
            dph = np.interp(N_val, N, dphi)
            ro = OMEGA_B0 * np.exp(-3.0 * N_val)
            rd = OMEGA_DM0 * np.exp(-3.0 * N_val - self.beta * (ph - self.phi_ref))
            rr = self.omega_r0 * np.exp(-4.0 * N_val)
            vv = self.V_rel(ph, self.V0)
            e2 = (ro + rd + rr + vv) / (1.0 - dph ** 2 / 6.0)
            de_e = -1.5 * (ro + rd + (4.0 / 3.0) * rr + e2 * dph ** 2 / 3.0) / e2

            ddo2 = -(2.0 + de_e) * ddo + (1.5 / e2) * (ro * do + rd * dd)
            ddd2 = -(2.0 + de_e - self.beta * dph) * ddd + (1.5 / e2) * (
                ro * do + (1.0 + 2.0 * self.beta ** 2) * rd * dd
            )
            return [ddo, ddo2, ddd, ddd2]

        a_init = np.exp(N_pert_start)
        sol_g = solve_ivp(growth_ode, [N_pert_start, 0.0], [a_init] * 4, t_eval=N_p, rtol=1e-7, atol=1e-9)

        ro_p, rd_p = rho_obs[mask], rho_dark[mask]
        delta_m = (ro_p * sol_g.y[0] + rd_p * sol_g.y[2]) / (ro_p + rd_p)
        f_growth = np.gradient(delta_m, N_p) / delta_m

        return {
            "N": N,
            "z": np.exp(-N) - 1.0,
            "E": E,
            "w_phi": w_phi,
            "NEC": rho_phi + p_phi,
            "N_p": N_p,
            "z_p": np.exp(-N_p) - 1.0,
            "delta_m": delta_m,
            "f_growth": f_growth,
        }


def solve_lcdm(N_start=-7.0, n_pts=1000):
    N = np.linspace(N_start, 0.0, n_pts)
    omega_r0 = omega_rad_total(0.0)
    omega_L0 = 1.0 - OMEGA_B0 - OMEGA_DM0 - omega_r0
    E = np.sqrt((OMEGA_B0 + OMEGA_DM0) * np.exp(-3.0 * N) + omega_r0 * np.exp(-4.0 * N) + omega_L0)

    N_pert_start = -4.6
    N_p = N[N >= N_pert_start]

    def growth_ode(N_val, y):
        d, dd = y
        rm = (OMEGA_B0 + OMEGA_DM0) * np.exp(-3.0 * N_val)
        rr = omega_r0 * np.exp(-4.0 * N_val)
        e2 = rm + rr + omega_L0
        de_e = -1.5 * (rm + (4.0 / 3.0) * rr) / e2
        return [dd, -(2.0 + de_e) * dd + (1.5 / e2) * rm * d]

    a_init = np.exp(N_pert_start)
    sol_g = solve_ivp(growth_ode, [N_pert_start, 0.0], [a_init, a_init], t_eval=N_p, rtol=1e-7, atol=1e-9)
    delta_m = sol_g.y[0]
    return {
        "N": N,
        "z": np.exp(-N) - 1.0,
        "E": E,
        "N_p": N_p,
        "z_p": np.exp(-N_p) - 1.0,
        "delta_m": delta_m,
        "f_growth": sol_g.y[1] / delta_m,
    }


if __name__ == "__main__":
    lcdm = solve_lcdm()
    lam_th = np.sqrt(2.0 / 3.0)
    rel_uncoupled = RelationalCosmology(lam=lam_th, phi_init=1.6, beta=0.0, delta_neff=0.0).solve()
    rel_coupled = RelationalCosmology(lam=lam_th, phi_init=1.6, beta=0.08, delta_neff=0.07).solve()

    norm = 0.811 / lcdm["delta_m"][-1]
    for m in (lcdm, rel_uncoupled, rel_coupled):
        m["sigma8"] = m["delta_m"] * norm
        m["fsigma8"] = m["f_growth"] * m["sigma8"]

    for name, m in [
        ("LambdaCDM", lcdm),
        ("Relational (beta=0)", rel_uncoupled),
        ("Relational (beta=0.08, dNeff=0.15)", rel_coupled),
    ]:
        w0 = m["w_phi"][-1] if "w_phi" in m else -1.0
        nec_min = np.min(m["NEC"]) if "NEC" in m else 0.0
        fs8_05 = np.interp(0.5, m["z_p"][::-1], m["fsigma8"][::-1])
        H_ratio = np.interp(0.5, m["z"][::-1], m["E"][::-1]) / np.interp(0.5, lcdm["z"][::-1], lcdm["E"][::-1])
        print(f"{name:34s} | w0={w0:6.3f} | min(rho+p)={nec_min:.2e} | H(0.5)/H_LCDM={H_ratio:.4f} | fs8(0.5)={fs8_05:.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    z_mask = lcdm["z"] <= 3.0
    zp_mask = lcdm["z_p"] <= 2.5

    axes[0, 0].axhline(-1.0, color="k", ls="--", lw=1.2, label=r"$\Lambda$CDM ($w=-1$)")
    axes[0, 0].plot(rel_uncoupled["z"][z_mask], rel_uncoupled["w_phi"][z_mask], lw=2, label="Relational (Uncoupled)")
    axes[0, 0].plot(rel_coupled["z"][z_mask], rel_coupled["w_phi"][z_mask], lw=2, label=r"Relational ($\beta_{\rm eff}=0.08, \Delta N_{\rm eff}=0.07$)")
    axes[0, 0].set(xlabel="Redshift $z$", ylabel=r"$w_\phi(z)$", title=r"Dark Energy Equation of State (NEC-Safe: $w \geq -1$)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].axhline(1.0, color="k", ls="--", lw=1.2)
    axes[0, 1].plot(rel_uncoupled["z"][z_mask], (rel_uncoupled["E"] / lcdm["E"])[z_mask], lw=2, label="Relational (Uncoupled)")
    axes[0, 1].plot(rel_coupled["z"][z_mask], (rel_coupled["E"] / lcdm["E"])[z_mask], lw=2, label="Relational (Coupled)")
    axes[0, 1].set(xlabel="Redshift $z$", ylabel=r"$H(z) / H_{\Lambda{\rm CDM}}(z)$", title=r"Expansion Rate Ratio vs. $\Lambda$CDM")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(lcdm["z_p"][zp_mask], lcdm["fsigma8"][zp_mask], "k--", lw=1.5, label=r"$\Lambda$CDM")
    axes[1, 0].plot(rel_uncoupled["z_p"][zp_mask], rel_uncoupled["fsigma8"][zp_mask], lw=2, label="Relational (Uncoupled)")
    axes[1, 0].plot(rel_coupled["z_p"][zp_mask], rel_coupled["fsigma8"][zp_mask], lw=2, label="Relational (Coupled)")
    axes[1, 0].set(xlabel="Redshift $z$", ylabel=r"$f\sigma_8(z)$", title="Linear Structure Growth Rate")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(rel_uncoupled["z"][z_mask], rel_uncoupled["NEC"][z_mask], lw=2, label=r"Uncoupled: $\rho_\phi + p_\phi$")
    axes[1, 1].plot(rel_coupled["z"][z_mask], rel_coupled["NEC"][z_mask], lw=2, label=r"Coupled: $\rho_\phi + p_\phi$")
    axes[1, 1].axhline(0.0, color="r", ls=":", lw=1.2, label=r"NEC Boundary ($\rho+p=0$)")
    axes[1, 1].set(xlabel="Redshift $z$", ylabel=r"$(\rho_\phi + p_\phi) / 3H_0^2 M_{\rm Pl}^2$", title=r"Null Energy Condition Check (Always $\geq 0$)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/Users/anshveerbindra/Documents/Relational Cosmology/relational_cosmology_predictions.png", dpi=180)
