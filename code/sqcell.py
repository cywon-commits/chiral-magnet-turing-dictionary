"""Magnet energy on a square cell of one period (Lx = Ly = 2*pi/q) for double-q (square) candidates.
Same functional as models.mag_energy_grad; the period q is optimized."""
import numpy as np
from scipy.optimize import minimize
from models import uniform_root
NS = 16; N2 = NS * NS
_n = np.fft.fftfreq(NS, 1.0 / NS)
KX0 = _n[None, :] * np.ones((NS, 1)); KY0 = _n[:, None] * np.ones((1, NS)); K20 = KX0**2 + KY0**2
XS = (2 * np.pi * np.arange(NS) / NS)[None, :] * np.ones((NS, 1)); YS = XS.T.copy()

def energy_grad(x, r, H, D=1.0, u=1.0):
    q = x[-1]; M = x[:-1].reshape(3, NS, NS); Mh = np.fft.fft2(M)
    Kx, Ky, K2 = q * KX0, q * KY0, q * q * K20
    dx = lambda fh: np.real(np.fft.ifft2(1j * Kx * fh)); dy = lambda fh: np.real(np.fft.ifft2(1j * Ky * fh))
    curl = np.array([dy(Mh[2]), -dx(Mh[2]), dx(Mh[1]) - dy(Mh[0])])
    M2 = (M**2).sum(0)
    e_loc = np.mean(0.5 * r * M2 + 0.25 * u * M2**2 - H * M[2])
    e_grad = 0.5 * np.sum(K2 * np.abs(Mh) ** 2) / N2**2; e_dmi = D * np.mean((M * curl).sum(0))
    g = r * M + u * M2 * M + np.real(np.fft.ifft2(K2 * Mh)) + 2 * D * curl; g[2] -= H
    return (e_loc + e_grad + e_dmi) * N2, np.concatenate([(g / N2).ravel(), [(2 * e_grad + e_dmi) / q]]) * N2

def seed(kind, r, H, q0, A=0.3, u=1.0):
    m0 = uniform_root(r, u, H); M = np.zeros((3, NS, NS)); M[2] += m0
    for qv in {"stripe": [(1.0, 0.0)], "square": [(1.0, 0.0), (0.0, 1.0)]}[kind]:
        th = qv[0] * XS + qv[1] * YS; zq = (-qv[1], qv[0])
        M[2] += A * np.cos(th); M[0] += -A * zq[0] * np.sin(th); M[1] += -A * zq[1] * np.sin(th)
    return np.concatenate([M.ravel(), [q0]])

def classify(M, tol=1e-4):
    P = (np.abs(np.fft.fft2(M) / N2) ** 2).sum(0); P[0, 0] = 0
    if np.sqrt(P.sum()) < tol: return "uni"
    a, b = P[0, 1], P[1, 0]
    if min(a, b) < 0.02 * max(a, b): return "stripe"
    return "square" if min(a, b) > 0.5 * max(a, b) else "rect"

def e_state(kind, r, H, As=(0.08, 0.3, 0.7), q0s=(0.8, 1.0)):
    best = (np.inf, None, None)
    for A in As:
        for q0 in q0s:
            res = minimize(energy_grad, seed(kind, r, H, q0, A=A), args=(r, H), jac=True, method="L-BFGS-B",
                           bounds=[(None, None)] * (3 * N2) + [(0.5, 1.8)], options=dict(maxiter=6000, maxcor=20, ftol=1e-14, gtol=1e-10))
            M = res.x[:-1].reshape(3, NS, NS)
            if classify(M) == kind and res.fun / N2 < best[0]: best = (res.fun / N2, res.x[-1], M)
    return best
