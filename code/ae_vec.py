"""Cubic amplitude-equation coefficients for a general N-component system whose linear operator depends on the
wave VECTOR (complex critical eigenvectors allowed), including all slaved second-order modes.

  d_t U = L(-i grad) U + Q(U,U) + C(U,U,U)

U = sum_j A_j e(k_j) exp(i k_j.x) + c.c. + W.   Returns g (triad), N_s, N_c(theta), gamma = N_c/N_s.
Slaved modes: 0, 2k, k1+k2, k1-k2.  When |k1+-k2| lies on the critical ring the critical component of the source is
projected out (it belongs to the amplitude equation of that mode, i.e. to the g term)."""
import numpy as np


def eigsys(L):
    lam, V = np.linalg.eig(L); Vi = np.linalg.inv(V); i = np.argmax(lam.real)
    return lam, V, Vi, i


def crit(Lf, k):
    lam, V, Vi, i = eigsys(Lf(k)); e = V[:, i]; l = Vi[i, :]
    ph = e[np.argmax(np.abs(e))]; ph = ph / abs(ph)            # fix phase: largest component real positive
    return lam[i], e / ph, l * ph


def slave(Lf, k, src, kc, tol=1e-6):
    L = Lf(k)
    if abs(np.linalg.norm(k) - kc) < tol * kc:                 # ring-resonant: drop the critical component
        lam, V, Vi, i = eigsys(L); c = Vi @ src; c[i] = 0.0; c = np.where(np.arange(len(c)) == i, 0, -c / np.where(np.arange(len(c)) == i, 1, lam))
        return V @ c
    return -np.linalg.solve(L, src)


def coeffs(Lf, Q, C, kc, theta, keep_slaved=True):
    k1 = kc * np.array([1.0, 0.0]); k2 = kc * np.array([np.cos(theta), np.sin(theta)])
    lam1, e1, l1 = crit(Lf, k1); _, e2, _ = crit(Lf, k2)
    # make the phase convention rotation-covariant: e2 must be the rotated e1; enforced by crit()'s phase fix for
    # models whose largest component is rotation invariant (scalar fields, m_z).
    b1, b2 = e1.conj(), e2.conj()
    z = np.zeros(2)
    Ns = 3 * C(e1, e1, b1); Nc = 6 * C(e1, e2, b2)
    if keep_slaved:
        w0_1 = slave(Lf, z, 2 * Q(e1, b1), kc); w0_2 = slave(Lf, z, 2 * Q(e2, b2), kc)
        w2 = slave(Lf, 2 * k1, Q(e1, e1), kc)
        wp = slave(Lf, k1 + k2, 2 * Q(e1, e2), kc); wm = slave(Lf, k1 - k2, 2 * Q(e1, b2), kc)
        Ns = Ns + 2 * Q(e1, w0_1) + 2 * Q(b1, w2)
        Nc = Nc + 2 * Q(e1, w0_2) + 2 * Q(b2, wp) + 2 * Q(e2, wm)
    Ns, Nc = l1 @ Ns, l1 @ Nc
    # triad coefficient (120 deg): k1 = -(k2+k3)
    ka = kc * np.array([-0.5, np.sqrt(3) / 2]); kb = kc * np.array([-0.5, -np.sqrt(3) / 2])
    _, ea, _ = crit(Lf, ka); _, eb, _ = crit(Lf, kb)
    g = l1 @ (2 * Q(ea.conj(), eb.conj()))
    return dict(eps=lam1.real, g=g, Ns=Ns, Nc=Nc, gamma=(Nc / Ns).real, e=e1, l=l1)


# ---------------------------------------------------------------- models
def magnet(r, H, D=1.0, u=1.0, J=1.0):
    from models import uniform_root
    m0 = uniform_root(r, u, H); mp, mz = r + u * m0**2, r + 3 * u * m0**2
    def Lf(k):
        kx, ky = k; k2 = kx * kx + ky * ky
        L = -np.diag([mp + J * k2, mp + J * k2, mz + J * k2]).astype(complex)
        cr = np.zeros((3, 3)); cr[0, 2] = ky; cr[1, 2] = -kx; cr[2, 0] = -ky; cr[2, 1] = kx
        return L - 2 * D * 1j * cr
    zh = np.array([0, 0, 1.0])
    Q = lambda x, y: -u * m0 * (x[2] * y + y[2] * x + (x @ y) * zh)
    C = lambda x, y, w: -u / 3 * ((x @ y) * w + (y @ w) * x + (w @ x) * y)
    kc = np.sqrt(max(D * D / J**2 - (u * m0**2) ** 2 / (4 * D * D), 0.0))
    return Lf, Q, C, kc, m0


def turing(a, hT=0.0, s1=None, p2=0.0, q2=0.0, pv=0.0):
    """core + mediator; extra two-species quadratic terms p2*u^2 + q2*u*v in the u equation."""
    import turing3 as T
    s1 = T.S1 if s1 is None else s1
    def Lf(k):
        k2 = k @ k
        return np.array([[a - k2, -1, 0], [T.B, -T.C - T.D * k2, 0], [0, 0, -T.RHO - T.DW * k2]], complex)
    def Q(x, y):
        return np.array([(hT + p2) * x[0] * y[0] + 0.5 * q2 * (x[0] * y[1] + x[1] * y[0]) + 0.5 * s1 * (x[0] * y[2] + x[2] * y[0]),
                         pv * x[0] * y[0], T.S2 * x[0] * y[0]])
    C = lambda x, y, w: np.array([-x[0] * y[0] * w[0], 0, 0])
    return Lf, Q, C, T.KC


if __name__ == "__main__":
    import turing3 as T
    print("== check 1: three-species Turing at h_T=0 vs closed formula")
    Lf, Q, C, kc = turing(T.AC)
    for t in (30, 60, 90, 120, 150):
        print(t, "%.5f" % coeffs(Lf, Q, C, kc, np.radians(t))["gamma"], "%.5f" % T.gamma_formula(np.radians(t)))
    print("== check 2: generic_AE at h_T=0.4 (theta=90,120)")
    Lf, Q, C, kc = turing(T.AC, hT=0.4)
    for t in (90, 120):
        print(t, "%.5f" % coeffs(Lf, Q, C, kc, np.radians(t))["gamma"], "%.5f" % T.generic_AE(T.params(hT=0.4), np.radians(t))["gamma"])
    print("== check 3: magnet, H->0, bare quartic vs (3+cos^2)/2")
    Lf, Q, C, kc, m0 = magnet(0.9, 1e-6)
    for t in (30, 90, 120):
        print(t, "%.5f" % coeffs(Lf, Q, C, kc, np.radians(t))["gamma"], "%.5f" % ((3 + np.cos(np.radians(t)) ** 2) / 2))
    print("== check 4: magnet at H=0.06, bare (no slaved) vs Eq.(5) of the paper")
    from reduce import mag_linear, reduce_coeffs
    Lr = mag_linear(0.9, 0.06); R = reduce_coeffs(Lr); c, s = Lr["c"], Lr["s"]
    Lf, Q, C, kc, m0 = magnet(0.9, 0.06)
    for t in (90, 120):
        ct = np.cos(np.radians(t)); g5 = (0.5 + c**4 + s**4 * ct**2) / (0.25 * (3 * (c**4 + s**4) + 2 * c * c * s * s))
        o = coeffs(Lf, Q, C, kc, np.radians(t), keep_slaved=False)
        print(t, "%.5f" % o["gamma"], "%.5f" % g5, " kc %.5f vs %.5f" % (kc, Lr["kc"]), " X bare: %.4f vs %.4f" % (o["eps"] * abs(o["Ns"].real) / abs(o["g"]) ** 2, R["X"]))
