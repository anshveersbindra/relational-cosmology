import sys
sys.path.insert(0, "/Users/anshveerbindra/Documents/Relational Cosmology")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
import mcmc_fit as mf

LAM_TH = np.sqrt(2.0 / 3.0)


def solve_momentum_theory(lam, phi_init, xi_rel, omega_m0, H0):
    omh2 = omega_m0 * (H0 / 100.0) ** 2
    _, s8_camb_0 = mf.light_sector_effects(0.0, omh2)
    _, omega_r0 = mf.omega_rad(H0, 0.0)

    def V_rel(phi, V0):
        return V0 * (1.0 - np.exp(-lam * phi)) ** 2

    def dV_dphi(phi, V0):
        e = np.exp(-lam * phi)
        return 2.0 * V0 * lam * e * (1.0 - e)

    def integrate_bg(V0, N_eval):
        def ode(N, y):
            phi, dphi = y
            rm = omega_m0 * np.exp(-3.0 * N)
            rr = omega_r0 * np.exp(-4.0 * N)
            denom = max(1.0 - dphi ** 2 / 6.0, 0.05)
            E2 = (rm + rr + V_rel(phi, V0)) / denom
            de_e = -1.5 * (rm + (4.0 / 3.0) * rr + E2 * dphi ** 2 / 3.0) / E2
            ddphi = -(3.0 + de_e) * dphi - (3.0 / E2) * dV_dphi(phi, V0)
            return [dphi, ddphi]

        return solve_ivp(ode, [N_eval[0], N_eval[-1]], [phi_init, 0.0], t_eval=N_eval, rtol=1e-4, atol=1e-6)

    N_bg = np.linspace(-7.05, 0.0, 160)
    V0_guess = (1.0 - omega_m0) / max((1.0 - np.exp(-lam * phi_init)) ** 2, 1e-6)

    def res_fn(V0):
        sol = integrate_bg(V0, N_bg)
        if not sol.success:
            return 1e3
        phi0, dphi0 = sol.y[0, -1], sol.y[1, -1]
        E2 = (omega_m0 + omega_r0 + V_rel(phi0, V0)) / max(1.0 - dphi0 ** 2 / 6.0, 0.05)
        return E2 - 1.0

    V0_opt = brentq(res_fn, 0.2 * V0_guess, 5.0 * V0_guess, xtol=1e-4)
    sol_bg = integrate_bg(V0_opt, N_bg)
    phi, dphi = sol_bg.y[0], sol_bg.y[1]
    E = np.sqrt((omega_m0 * np.exp(-3.0 * N_bg) + omega_r0 * np.exp(-4.0 * N_bg) + V_rel(phi, V0_opt)) / (1.0 - dphi ** 2 / 6.0))
    z_bg = np.exp(-N_bg) - 1.0

    # Compute w0, wa over z in [0, 1]
    rho_phi = 0.5 * (E ** 2) * (dphi ** 2) / 3.0 + V_rel(phi, V0_opt)
    p_phi = 0.5 * (E ** 2) * (dphi ** 2) / 3.0 - V_rel(phi, V0_opt)
    w_phi = p_phi / rho_phi
    a_bg = np.exp(N_bg)
    m_fit = a_bg >= 0.5
    A = np.column_stack([np.ones(np.sum(m_fit)), 1.0 - a_bg[m_fit]])
    w0, wa = np.linalg.lstsq(A, w_phi[m_fit], rcond=None)[0]

    mask = N_bg >= -4.6
    N_p = N_bg[mask]

    def growth_ode(N_val, y):
        d, dd = y
        ph = np.interp(N_val, N_bg, phi)
        dph = np.interp(N_val, N_bg, dphi)
        rm = omega_m0 * np.exp(-3.0 * N_val)
        rr_v = omega_r0 * np.exp(-4.0 * N_val)
        e2 = (rm + rr_v + V_rel(ph, V0_opt)) / (1.0 - dph ** 2 / 6.0)
        de_e = -1.5 * (rm + (4.0 / 3.0) * rr_v + e2 * dph ** 2 / 3.0) / e2
        # Relational momentum-exchange friction: Gamma_rel = xi_rel * (phi'^2 * E^2 / (3 * rm))
        gamma_rel = xi_rel * (dph ** 2) * e2 / (3.0 * rm)
        return [dd, -(2.0 + de_e + gamma_rel) * dd + (1.5 / e2) * rm * d]

    a_init = np.exp(N_p[0])
    sol_g = solve_ivp(growth_ode, [N_p[0], 0.0], [a_init, a_init], t_eval=N_p, rtol=1e-4, atol=1e-6)
    delta_m = sol_g.y[0]
    f_growth = sol_g.y[1] / delta_m

    # Reference LCDM growth factor at same (omega_m0, H0)
    omega_L0 = 1.0 - omega_m0 - omega_r0
    def lcdm_g_ode(N_val, y):
        d, dd = y
        rm = omega_m0 * np.exp(-3.0 * N_val)
        rr_v = omega_r0 * np.exp(-4.0 * N_val)
        e2 = rm + rr_v + omega_L0
        de_e = -1.5 * (rm + (4.0 / 3.0) * rr_v) / e2
        return [dd, -(2.0 + de_e) * dd + (1.5 / e2) * rm * d]
    sol_gl = solve_ivp(lcdm_g_ode, [N_p[0], 0.0], [a_init, a_init], t_eval=N_p, rtol=1e-4, atol=1e-6)
    growth_ratio = delta_m[-1] / sol_gl.y[0, -1]

    sigma8_0 = s8_camb_0 * growth_ratio
    sigma8_z = (delta_m / delta_m[-1]) * sigma8_0
    fsigma8 = f_growth * sigma8_z
    S8_0 = sigma8_0 * np.sqrt(omega_m0 / 0.3)

    return z_bg[::-1], E[::-1], (np.exp(-N_p) - 1.0)[::-1], fsigma8[::-1], S8_0, w0, wa


if __name__ == "__main__":
    # Compare LCDM vs Relational Momentum-Exchange (lambda_th = sqrt(2/3), free phi_init, xi_rel)
    for label, s8_obs, n_pts in [
        ("DESI DR2 + DES Y3 (22 pts)", (0.776, 0.017), 22),
        ("DESI DR2 + KiDS-Legacy (22 pts)", (0.815, 0.018), 22),
        ("DESI DR2 + No S8 (21 pts)", None, 21),
    ]:
        def l_fn(p):
            om, h0 = p
            if not (0.25 <= om <= 0.38 and 64.0 <= h0 <= 72.0):
                return 1e9
            zb, eb, zp, fp, s8v = mf.solve_lcdm_params(om, h0)
            return mf.eval_chi2(zb, eb, zp, fp, s8v, h0, om, 0.0, s8_obs, "dr2")

        def m_fn(p):
            ph, xi, om, h0 = p
            if not (0.6 <= ph <= 4.0 and 0.0 <= xi <= 30.0 and 0.25 <= om <= 0.38 and 64.0 <= h0 <= 72.0):
                return 1e9
            try:
                zb, eb, zp, fp, s8v, _, _ = solve_momentum_theory(LAM_TH, ph, xi, om, h0)
                return mf.eval_chi2(zb, eb, zp, fp, s8v, h0, om, 0.0, s8_obs, "dr2")
            except Exception:
                return 1e9

        r_l = minimize(l_fn, [0.319, 67.7], method="Nelder-Mead")
        r_m = minimize(m_fn, [1.3, 4.0, 0.312, 67.6], method="Nelder-Mead", options={"maxiter": 600})
        ph_b, xi_b, om_b, h0_b = r_m.x
        zb, eb, zp, fp, s8_b, w0_b, wa_b = solve_momentum_theory(LAM_TH, ph_b, xi_b, om_b, h0_b)
        parts = mf.eval_chi2_parts(zb, eb, zp, fp, s8_b, h0_b, om_b, 0.0, s8_obs, "dr2")
        dc2 = r_m.fun - r_l.fun
        print(f"\n{label}:")
        print(f"  LCDM     : chi2={r_l.fun:.2f}")
        print(f"  Momentum : chi2={r_m.fun:.2f} (dchi2={dc2:+.2f}, dAIC={dc2+4:+.2f}, dBIC={dc2+2*np.log(n_pts):+.2f})")
        print(f"  Params   : phi_init={ph_b:.3f}, xi_rel={xi_b:.2f}, Om={om_b:.4f}, H0={h0_b:.2f}, S8={s8_b:.4f}, w0={w0_b:.3f}, wa={wa_b:.3f}")
        print(f"  Parts    : CMB={parts[0]:.2f}, BAO={parts[1]:.2f}, RSD={parts[2]:.2f}, S8={parts[3]:.2f}")
