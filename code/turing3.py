"""3-species Turing model with gamma(120°)=13/8 at the codimension-2 point (g=0).

 u_t = ∇²u      + a u - v + hT u² + s1 u w - u³
 v_t = d ∇²v    + b u - c v
 w_t = dw ∇²w   - rho w + s2 u²

(u,v): classic activator–inhibitor Turing core (b,c,d)=(2,1.5,10) -> a_c=0.74443, k_c=0.54517.
w: linearly stable, diffusing 'mediator' produced by u² and feeding back through s1 u w.
Two-species remark: at g=0 the complement of e† is spanned by D e (since e†De=0 at k_c) and L(k)^{-1}De ∝ e for
k≠k_c, so all NON-resonant slaved modes drop out and gamma(θ)=2 for every θ except the ring-resonant angles
60°/120°, where the q_i±q_j mode lies on |k|=k_c and can shift gamma. Two species therefore give a
discontinuous gamma(θ); a diffusing third species gives the smooth gamma(θ) needed to mimic the magnet.
gamma(θ) = [-6 + S(2/rho + 2/(rho+dw Q-²) + 2/(rho+dw Q+²))] / [-3 + S(2/rho + 1/(rho+4 dw kc²))],
S = s1 s2, Q±² = 2kc²(1±cosθ).  rho=1, dw kc²=1, S=-15  ->  gamma(60°)=gamma(120°)=13/8 exactly.
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

B, C, D = 2.2840800972747184, 1.5, 10.0   # b tuned: xi0*k_c = 1 (magnet: D/sqrt(J) = 1)


def core_crit():
    J = lambda a: np.array([[a, -1.0], [B, -C]])
    gr = lambda a, k: np.max(np.linalg.eigvals(J(a) - k * k * np.diag([1, D])).real)
    f = lambda a: -minimize_scalar(lambda k: -gr(a, k), bounds=(0.05, 3), method="bounded").fun
    ac = brentq(f, 0.0, 1.3)
    kc = minimize_scalar(lambda k: -gr(ac, k), bounds=(0.05, 3), method="bounded").x
    return ac, kc


AC, KC = core_crit()
RHO = 1.0
DW = 1.0 / KC**2
S1, S2 = -3.0, 5.0   # S = -15


def params(a=AC, hT=0.0):
    return dict(a=a, b=B, c=C, d=D, dw=DW, rho=RHO, s1=S1, s2=S2, hT=hT)


def kinetics(U, P):
    u, v, w = U
    return np.array([P["a"] * u - v + P["hT"] * u**2 + P["s1"] * u * w - u**3,
                     P["b"] * u - P["c"] * v,
                     -P["rho"] * w + P["s2"] * u**2])


def Lk(k, P):
    J = np.array([[P["a"], -1, 0], [P["b"], -P["c"], 0], [0, 0, -P["rho"]]], float)
    return J - k * k * np.diag([1.0, P["d"], P["dw"]])


def generic_AE(P, theta=np.radians(120), eps=0.1):
    """Generic N-component amplitude-equation coefficients using numerical Taylor forms of the kinetics.
    Slaved modes at 0, 2q, q1-q2 and (resonant-ring) q1+q2 via pseudo-inverse on the complement of e†."""
    Pc = dict(P, a=AC)
    M = Lk(KC, Pc)
    w_, V = np.linalg.eig(M); i = np.argmax(w_.real); e = np.real(V[:, i]); e /= e[0]
    wl, U = np.linalg.eig(M.T); j = np.argmax(wl.real); ed = np.real(U[:, j]); ed /= ed @ e
    F = lambda x: kinetics(x.reshape(3, 1), Pc).ravel()
    def Q(x, y):  # symmetric bilinear: (F(x+y)+F(-x-y)-F(x-y)-F(-x+y))/8 ... use polarization of 2nd-order part
        q = lambda z: 0.5 * (F(eps * z) + F(-eps * z)) / eps**2  # = quadratic form Q(z,z)
        return 0.25 * (q(x + y) - q(x - y))
    def Cf(x):  # cubic form C(x,x,x)
        return (F(eps * x) - F(-eps * x) - 2 * eps * (Lk(0, Pc) @ x)) / (2 * eps**3)
    Qee = Q(e, e)
    gT = 2 * ed @ Qee
    Pcomp = np.eye(3) - np.outer(e, ed)
    def slave(k, src):
        Mk = Lk(k, Pc)
        if abs(k - KC) < 1e-9:
            return -np.linalg.pinv(Mk) @ (Pcomp @ src)
        return -np.linalg.solve(Mk, src)
    Ceee = ed @ Cf(e)
    W0 = slave(0, 2 * Qee); W2 = slave(2 * KC, Qee)
    Qm = KC * np.sqrt(2 * (1 - np.cos(theta))); Qp = KC * np.sqrt(2 * (1 + np.cos(theta)))
    Wm = slave(Qm, 2 * Qee); Wp = slave(Qp, 2 * Qee)
    Ns = 3 * Ceee + 2 * ed @ Q(e, W0) + 2 * ed @ Q(e, W2)
    Nc = 6 * Ceee + 2 * ed @ Q(e, W0) + 2 * ed @ Q(e, Wm) + 2 * ed @ Q(e, Wp)
    s = np.max(np.linalg.eigvals(Lk(KC, P)).real)
    return dict(e=e, ed=ed, gT=gT, Ns=Ns, Nc=Nc, gamma=Nc / Ns, s=s,
                X=s * abs(Ns) / gT**2 if gT != 0 else np.nan)


def gamma_formula(theta):
    S = S1 * S2; dl = DW * KC**2
    Qm2 = 2 * (1 - np.cos(theta)); Qp2 = 2 * (1 + np.cos(theta))
    Ns = -3 + S * (2 / RHO + 1 / (RHO + 4 * dl))
    Nc = -6 + S * (2 / RHO + 2 / (RHO + dl * Qm2) + 2 / (RHO + dl * Qp2))
    return Nc / Ns


if __name__ == "__main__":
    print(f"a_c={AC:.6f} k_c={KC:.6f} dw={DW:.4f}")
    for t in (30, 60, 90, 120, 150):
        G = generic_AE(params(), np.radians(t))
        print(f"theta={t:3d}: gamma generic={G['gamma']:.5f} formula={gamma_formula(np.radians(t)):.5f} magnet={(3+np.cos(np.radians(t))**2)/2:.5f}  Ns={G['Ns']:.4f} gT={G['gT']:.1e}")
    for hT in (0.01, 0.03):
        G = generic_AE(params(hT=hT)); print("hT", hT, "gT", G["gT"], "gamma(120)", G["gamma"])
