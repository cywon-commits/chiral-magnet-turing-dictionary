"""Mean-field energies on a rectangular cell commensurate with a hexagonal (triple-q) lattice.
Reciprocal vectors q1=q(1,0), q2=q(-1/2, sqrt3/2), q3=q(-1/2,-sqrt3/2).
Cell: Lx=4pi/q, Ly=4pi/(sqrt3 q); wavevectors K = q*kappa, kappa=(n/2, sqrt3/2 m).
M1: soft-spin chiral magnet (bulk DMI), 3-component M(x,y)
    f = r/2|M|^2 + 1/2 sum(d_i M_j)^2 + D M.(curl M) + u/4 |M|^4 - H Mz
M2: scalar Swift-Hohenberg / Brazovskii in field
    f = r/2 psi^2 + 1/2[(1+lap)psi]^2 + 1/4 psi^4 - h psi
"""
import numpy as np
from scipy.optimize import minimize

import os
NX, NY = int(os.environ.get('NX', 32)), int(os.environ.get('NY', 18))
N = NX * NY
n = np.fft.fftfreq(NX, 1.0 / NX)
m = np.fft.fftfreq(NY, 1.0 / NY)
KAPX = (n / 2.0)[None, :] * np.ones((NY, 1))
KAPY = (np.sqrt(3) / 2.0 * m)[:, None] * np.ones((1, NX))
KAP2 = KAPX**2 + KAPY**2
# real-space coords in units where q=1
X = (4 * np.pi * np.arange(NX) / NX)[None, :] * np.ones((NY, 1))
Y = (4 * np.pi / np.sqrt(3) * np.arange(NY) / NY)[:, None] * np.ones((1, NX))
QV = [np.array([1.0, 0.0]), np.array([-0.5, np.sqrt(3) / 2]), np.array([-0.5, -np.sqrt(3) / 2])]
# fft indices of q_j peaks (n,m): q1=(2,0), q2=(-1,1), q3=(-1,-1)
PEAKS = [(0, 2), (1, -1), (-1, -1)]  # (row m, col n)


def uniform_root(r, u, H):
    roots = np.roots([u, 0.0, r, -H])
    rr = roots[np.abs(roots.imag) < 1e-9].real
    return rr.max()


# ---------------- M1 magnet -----------------
def mag_energy_grad(x, r, H, D=1.0, u=1.0):
    q = x[-1]
    M = x[:-1].reshape(3, NY, NX)
    Mh = np.fft.fft2(M)
    Kx, Ky = q * KAPX, q * KAPY
    K2 = q * q * KAP2
    dx = lambda fh: np.real(np.fft.ifft2(1j * Kx * fh))
    dy = lambda fh: np.real(np.fft.ifft2(1j * Ky * fh))
    curl = np.array([dy(Mh[2]), -dx(Mh[2]), dx(Mh[1]) - dy(Mh[0])])
    M2 = (M**2).sum(0)
    e_loc = np.mean(0.5 * r * M2 + 0.25 * u * M2**2 - H * M[2])
    e_grad = 0.5 * np.sum(K2 * np.abs(Mh) ** 2) / N**2
    e_dmi = D * np.mean((M * curl).sum(0))
    E = e_loc + e_grad + e_dmi
    lapM = np.real(np.fft.ifft2(K2 * Mh))
    g = r * M + u * M2 * M + lapM + 2 * D * curl
    g[2] -= H
    g /= N
    gq = (2 * e_grad + e_dmi) / q
    return E * N, np.concatenate([g.ravel(), [gq]]) * N


def mag_seed(kind, r, H, q0, A=0.3, D=1.0, u=1.0, phase=0.0):
    m0 = uniform_root(r, u, H)
    M = np.zeros((3, NY, NX))
    M[2] += m0
    js = {"uni": [], "stripe": [0], "hex": [0, 1, 2]}[kind]
    for j in js:
        qv = QV[j]
        th = qv[0] * X + qv[1] * Y + (phase if j == 0 else 0.0)
        zq = np.array([-qv[1], qv[0]])  # z x qhat
        M[2] += A * np.cos(th)
        M[0] += -A * zq[0] * np.sin(th)
        M[1] += -A * zq[1] * np.sin(th)
    if kind == "uni":
        M += 1e-3 * np.random.default_rng(0).standard_normal(M.shape)
    return np.concatenate([M.ravel(), [q0]])


def peak_amps(F):
    """F: (..., NY, NX) real fields; returns amplitude at the three q_j peaks (summed over components)."""
    Fh = np.fft.fft2(F) / N
    Fh = Fh.reshape(-1, NY, NX)
    return np.array([np.sqrt(np.sum(np.abs(Fh[:, mm, nn]) ** 2)) * 2 for (mm, nn) in PEAKS])


def classify_field(F, tol=2e-3):
    """power-spectrum based: count lattice directions in dominant shell"""
    Fh = np.fft.fft2(F) / N
    P = (np.abs(Fh.reshape(-1, NY, NX)) ** 2).sum(0)
    P[0, 0] = 0
    if np.sqrt(P.sum()) < tol:
        return "uni"
    i = np.unravel_index(np.argmax(P), P.shape)
    k2 = KAP2[i]
    shell = (np.abs(KAP2 - k2) < 1e-6) & (P > 0.25 * P[i])
    ang = np.round(np.degrees(np.arctan2(KAPY[shell], KAPX[shell])) % 180, 3)
    nd = len(set(ang))
    return {1: "stripe", 3: "hex"}.get(nd, "other%d" % nd)


def classify(amps, tol=2e-3):
    a = np.sort(amps)[::-1]
    if a[0] < tol:
        return "uni"
    if a[1] < 0.15 * a[0]:
        return "stripe"
    if a[2] > 0.5 * a[0]:
        return "hex"
    return "other"


def relax(fun, x0, args, qb=(0.6, 1.7)):
    bounds = [(None, None)] * (len(x0) - 1) + [qb]
    res = minimize(fun, x0, args=args, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=4000, maxcor=20, ftol=1e-13, gtol=1e-9))
    return res


def mag_point(r, H, D=1.0, u=1.0):
    out = {}
    m0 = uniform_root(r, u, H)
    out["uni"] = (0.5 * r * m0**2 + 0.25 * u * m0**4 - H * m0, "uni", 0, m0)
    for kind, ph in [("stripe", 0.0), ("hex", 0.0), ("hex", np.pi)]:
        best = None
        for q0 in (0.7 * D, 1.0 * D):
            x0 = mag_seed(kind, r, H, q0, D=D, u=u, phase=ph)
            res = relax(mag_energy_grad, x0, (r, H, D, u))
            E = res.fun / N
            M = res.x[:-1].reshape(3, NY, NX)
            cls = classify_field(M)
            if best is None or E < best[0]:
                best = (E, cls, res.x[-1], M[2].mean())
        out[kind + ("" if ph == 0 else "-")] = best
    return out


# ---------------- M2 scalar SH -----------------
def sh_energy_grad(x, r, h):
    q = x[-1]
    p = x[:-1].reshape(NY, NX)
    ph = np.fft.fft2(p)
    L = (1 - q * q * KAP2)
    e = np.mean(0.5 * r * p**2 + 0.25 * p**4 - h * p) + 0.5 * np.sum(L**2 * np.abs(ph) ** 2) / N**2
    g = (r * p + p**3 - h + np.real(np.fft.ifft2(L**2 * ph))) / N
    gq = np.sum(L * (-2 * q * KAP2) * np.abs(ph) ** 2) / N**2
    return e * N, np.concatenate([g.ravel(), [gq]]) * N


def sh_seed(kind, r, h, q0, A=0.3, phase=0.0):
    p0 = uniform_root(r + 1.0, 1.0, h)
    p = np.zeros((NY, NX)) + p0
    js = {"uni": [], "stripe": [0], "hex": [0, 1, 2]}[kind]
    for j in js:
        qv = QV[j]
        p += A * np.cos(qv[0] * X + qv[1] * Y + (phase if j == 0 else 0.0))
    return np.concatenate([p.ravel(), [q0]])


def sh_point(r, h):
    out = {}
    p0 = uniform_root(r + 1.0, 1.0, h)
    out["uni"] = (0.5 * (r + 1) * p0**2 + 0.25 * p0**4 - h * p0, "uni", 0, p0)
    for kind, ph in [("stripe", 0.0), ("hex", 0.0), ("hex", np.pi)]:
        best = None
        for q0 in (0.9, 1.0):
            x0 = sh_seed(kind, r, h, q0, phase=ph)
            res = relax(sh_energy_grad, x0, (r, h))
            E = res.fun / N
            p = res.x[:-1].reshape(NY, NX)
            cls = classify_field(p)
            if best is None or E < best[0]:
                best = (E, cls, res.x[-1], p.mean())
        out[kind + ("" if ph == 0 else "-")] = best
    return out


def winner(out):
    k = min(out, key=lambda s: out[s][0])
    return out[k][1], out[k]
