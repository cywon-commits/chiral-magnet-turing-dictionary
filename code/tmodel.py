"""Turing model whose parameters are read off the chiral magnet at each (r, H).

Turing (activator u = m_z - m0, inhibitor v, mediator w):
  u_t = J∇²u + a u - v - hT u²... (written variationally below)
  τv v_t = J∇²v - μ⊥ v + (4D²μ⊥/J) u          (c = μ⊥ = H/m0, d = J, b = 4D²μ⊥/J)
  τw w_t = dw∇²w - w + u²
Adiabatic (variational) limit: u_t = -δF_T/δu with
  F_T = ∫ (J/2)|∇u|² - (a/2)u² + ½ u K_v u - (hT/3)u³ + (κ/4)u⁴ + (Σ/4) u² K_w u²
  K_v(k) = (4D²μ⊥/J)/(μ⊥+Jk²),  K_w(k) = 1/(1+dw k²),  a = 4D²/J - μz.
Linear part = exact Schur complement of the magnet Hessian (m⊥ eliminated).
Nonlinear part from the magnet normal form in m_z-amplitude units (b = c·a_mode):
  hT = 3 u m0 (1 + s²/(2c²))              [triad: local u m0 m_z³ + in-plane u m0 m_z |m⊥|²]
  κ, Σ from  3κ/32 + (Σ/4)(Kw0/4+Kw2/8) = q_s/c⁴ ,  3κ/8 + (Σ/4)(Kw0+Kw-+Kw+)/2 = q_c/c⁴
  dw kc² = 1 (Kw0=1, Kw(2kc)=1/5, Kw(√3kc)=1/4, Kw(kc)=1/2).
"""
import numpy as np
from scipy.optimize import minimize
from models import NX, NY, N, KAP2, X, Y, QV, classify_field, uniform_root
from reduce import mag_linear, reduce_coeffs


def turing_params(r, H, D=1.0, J=1.0, u=1.0):
    L = mag_linear(r, H, D, u); R = reduce_coeffs(L)
    c, s, m0 = L["c"], L["s"], L["m0"]
    mp, mz, kc = L["mp"], L["mz"], L["kc"]
    hT = 3 * u * m0 * (1 + s * s / (2 * c * c))
    qs_b, qc_b = R["qs"] / c**4, R["qc"] / c**4
    A = np.array([[3 / 32, (1 / 4) * (1 / 4 + (1 / 5) / 8)], [3 / 8, (1 / 4) * (1 + 1 / 4 + 1 / 2) / 2]])
    kap, Sig = np.linalg.solve(A, [qs_b, qc_b])
    return dict(J=J, D=D, a=4 * D * D / J - mz, mp=mp, bv=4 * D * D * mp / J, hT=hT, kap=kap, Sig=Sig,
                dw=1.0 / kc**2, kc=kc, m0=m0, c=c, s=s, X_mag=R["X"], gamma_mag=R["gamma"])


def lam_T(k, P):
    return -P["a"] + P["J"] * k * k + P["bv"] / (P["mp"] + P["J"] * k * k)


def energy_grad(x, P):
    q = x[-1]; uf = x[:-1].reshape(NY, NX)
    K2 = q * q * KAP2
    Kv = P["bv"] / (P["mp"] + P["J"] * K2); Kw = 1.0 / (1 + P["dw"] * K2)
    uh = np.fft.fft2(uf); u2 = uf**2; u2h = np.fft.fft2(u2)
    lin = P["J"] * K2 + Kv
    E = (np.mean(-0.5 * P["a"] * uf**2 - P["hT"] / 3 * uf**3 + P["kap"] / 4 * uf**4)
         + 0.5 * np.sum(lin * np.abs(uh) ** 2) / N**2 + P["Sig"] / 4 * np.sum(Kw * np.abs(u2h) ** 2) / N**2)
    g = (-P["a"] * uf - P["hT"] * uf**2 + P["kap"] * uf**3 + np.real(np.fft.ifft2(lin * uh))
         + P["Sig"] * uf * np.real(np.fft.ifft2(Kw * u2h))) / N
    dKv = -P["bv"] * 2 * P["J"] * q * KAP2 / (P["mp"] + P["J"] * K2) ** 2
    dKw = -2 * P["dw"] * q * KAP2 / (1 + P["dw"] * K2) ** 2
    gq = np.sum((P["J"] * q * KAP2 + 0.5 * dKv) * np.abs(uh) ** 2) / N**2 + P["Sig"] / 4 * np.sum(dKw * np.abs(u2h) ** 2) / N**2
    return E * N, np.concatenate([g.ravel(), [gq]]) * N


def seed(kind, P, A):
    uf = np.zeros((NY, NX))
    js = {"uni": [], "stripe": [0], "hex": [0, 1, 2]}[kind]
    for j in js:
        uf += A * np.cos(QV[j][0] * X + QV[j][1] * Y)
    return uf


def e_state(P, kind):
    if kind == "uni":
        return 0.0
    best = np.inf
    for A in (0.3 * P["m0"], P["m0"]):
        for sgn in ((1,) if kind == "stripe" else (1, -1)):
            x0 = np.concatenate([(sgn * seed(kind, P, A)).ravel(), [P["kc"]]])
            res = minimize(energy_grad, x0, args=(P,), jac=True, method="L-BFGS-B",
                           bounds=[(None, None)] * (N) + [(0.6 * P["kc"], 1.7 * P["kc"])],
                           options=dict(maxiter=4000, maxcor=20, ftol=1e-14, gtol=1e-10))
            F = res.x[:-1].reshape(NY, NX)
            if classify_field(F, tol=1e-5) == kind and res.fun / N < best:
                best = res.fun / N
    return best


if __name__ == "__main__":
    for (r, H) in [(0.99, 0.03), (0.9, 0.1), (0.5, 0.3)]:
        P = turing_params(r, H)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in P.items()})
        ks = np.linspace(0.2, 2, 7)
        L = mag_linear(r, H)
        print("  lam_T(k):", np.round([lam_T(k, P) for k in ks], 4))
        for kind in ("stripe", "hex"):
            print("  ", kind, e_state(P, kind))
