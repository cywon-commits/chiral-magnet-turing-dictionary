"""One-mode (leading-order amplitude-equation) reduction for M1 (magnet) and M2 (scalar SH)."""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from models import uniform_root

COSA = -0.5  # angle between triad wavevectors (120 deg)


def mag_linear(r, H, D=1.0, u=1.0):
    m0 = uniform_root(r, u, H)
    mp, mz = r + u * m0**2, r + 3 * u * m0**2
    lam = lambda k: k * k + 0.5 * (mz + mp) - np.sqrt((0.5 * (mz - mp)) ** 2 + 4 * D * D * k * k)
    res = minimize_scalar(lam, bounds=(0, 5 * D + 1), method="bounded")
    kc, lc = res.x, res.fun
    if lam(0.0) <= lc + 1e-12:
        kc, lc = 0.0, lam(0.0)
    Hm = np.array([[mz + kc**2, 2 * D * kc], [2 * D * kc, mp + kc**2]])
    w, v = np.linalg.eigh(Hm)
    c, s = abs(v[0, 0]), abs(v[1, 0])
    h = 1e-4
    lpp = (lam(kc + h) - 2 * lam(kc) + lam(kc - h)) / h**2 if kc > 0 else np.nan
    return dict(m0=m0, kc=kc, lam=lc, c=c, s=s, C=u * m0, u=u, lpp=lpp, mp=mp, mz=mz)


def sh_linear(r, h):
    p0 = uniform_root(r + 1.0, 1.0, h)
    return dict(m0=p0, kc=1.0, lam=r + 3 * p0**2, c=1.0, s=0.0, C=p0, u=1.0, lpp=8.0)


def reduce_coeffs(L):
    c, s, u, C = L["c"], L["s"], L["u"], L["C"]
    k3 = 1.5 * C * c * (c * c - s * s * COSA)
    qs = u / 4 * (3 * (c**4 + s**4) + 2 * c * c * s * s) / 8
    qc = u / 4 * (0.5 + c**4 + s**4 * COSA**2)
    gam = qc / (2 * qs)
    X = -2 * L["lam"] * qs / k3**2 if k3 != 0 else np.inf * np.sign(-L["lam"])
    eh = -L["lam"] / (L["kc"] ** 2 * L["lpp"]) if L["kc"] > 0 else np.nan
    return dict(k3=k3, qs=qs, qc=qc, gamma=gam, X=X, epshat=eh)


# ---- amplitude-equation phase boundaries in (X, gamma) ----
def f_hex(X, gam):
    b = 1 + 2 * gam
    disc = 1 + 4 * b * X
    if disc < 0:
        return 0.0
    A = (1 + np.sqrt(disc)) / (2 * b)
    return min(0.0, -3 * X * A * A - 2 * A**3 + 1.5 * b * A**4)


def f_str(X):
    return -0.5 * X * X if X > 0 else 0.0


def ae_phase(X, gam):
    fs, fh = f_str(X), f_hex(X, gam)
    m = min(0.0, fs, fh)
    return "uni" if m == 0.0 else ("stripe" if fs < fh else "hex")


def ae_boundaries(gam):
    Xuh = -2.0 / (9 * (1 + 2 * gam))  # analytic: f_hex=0=f_hex'  
    Xhs = brentq(lambda X: f_hex(X, gam) - f_str(X), 1e-6, 1e4)
    return Xuh, Xhs


if __name__ == "__main__":
    for g in (2.0, 13 / 8):
        print("gamma", g, "X_uh, X_hs =", ae_boundaries(g))
    print("magnet r=0.5,H=0.3", mag_linear(0.5, 0.3), reduce_coeffs(mag_linear(0.5, 0.3)))
    print("sh r=-0.3,h=0.1", reduce_coeffs(sh_linear(-0.3, 0.1)))
