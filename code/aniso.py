"""Chiral magnet with easy-plane anisotropy at zero field:
  f = r/2|M|^2 + 1/2 (d_i M_j)^2 + D M.curl M + u/4 |M|^4 + beta/2 M_z^2      (J = D = u = 1)
Candidates: paramagnet, in-plane ferromagnet, helix (stripe), hexagonal triple-q, square double-q (meron lattice).
Onset of the helix: r_c = (D - beta/4D)^2 at k_c^2 = D^2 - beta^2/16D^2;  c^2/s^2 = (2D^2 - beta/2)/(2D^2 + beta/2);
gamma(90) < 1  <=>  c^2 < 1/4  <=>  beta > 2 D^2."""
import numpy as np, pickle, sys
from scipy.optimize import minimize
import models as Mo, sqcell as Sq

def cs2(beta): c2 = (2 - beta/2)/4.0; return c2, 1 - c2          # c^2 = (2-beta/2)/4 for D=1
def gamma(theta, beta):
    c2, s2 = cs2(beta); return (0.5 + c2**2 + s2**2*np.cos(theta)**2)/(0.25*(3*(c2**2 + s2**2) + 2*c2*s2))
def rc(beta): return (1 - beta/4.0)**2
def kc(beta): return np.sqrt(1 - beta**2/16.0)

def make(cell):
    if cell == "hex": ny, nx, KX0, KY0, X, Y = Mo.NY, Mo.NX, Mo.KAPX, Mo.KAPY, Mo.X, Mo.Y
    else: ny, nx, KX0, KY0, X, Y = Sq.NS, Sq.NS, Sq.KX0, Sq.KY0, Sq.XS, Sq.YS
    N = nx*ny; K20 = KX0**2 + KY0**2
    def eg(x, r, beta):
        q = x[-1]; M = x[:-1].reshape(3, ny, nx); Mh = np.fft.fft2(M); Kx, Ky, K2 = q*KX0, q*KY0, q*q*K20
        dx = lambda fh: np.real(np.fft.ifft2(1j*Kx*fh)); dy = lambda fh: np.real(np.fft.ifft2(1j*Ky*fh))
        curl = np.array([dy(Mh[2]), -dx(Mh[2]), dx(Mh[1]) - dy(Mh[0])]); M2 = (M**2).sum(0)
        e_loc = np.mean(0.5*r*M2 + 0.25*M2**2 + 0.5*beta*M[2]**2)
        e_grad = 0.5*np.sum(K2*np.abs(Mh)**2)/N**2; e_dmi = np.mean((M*curl).sum(0))
        g = r*M + M2*M + np.real(np.fft.ifft2(K2*Mh)) + 2*curl; g[2] += beta*M[2]
        return (e_loc + e_grad + e_dmi)*N, np.concatenate([(g/N).ravel(), [(2*e_grad + e_dmi)/q]])*N
    def seed(qs, beta, A, q0):
        c2, s2 = cs2(beta); c, s = np.sqrt(max(c2, 0)), np.sqrt(s2); M = np.zeros((3, ny, nx))
        for qv in qs:
            th = qv[0]*X + qv[1]*Y; zq = (-qv[1], qv[0])
            M[2] += A*c*np.cos(th); M[0] += -A*s*zq[0]*np.sin(th); M[1] += -A*s*zq[1]*np.sin(th)
        return np.concatenate([M.ravel(), [q0]])
    def nmodes(M):
        P = (np.abs(np.fft.fft2(M)/N)**2).sum(0); P[0, 0] = 0
        if np.sqrt(P.sum()) < 1e-5: return 0
        k2 = K20[np.unravel_index(np.argmax(P), P.shape)]; sh = (np.abs(K20 - k2) < 1e-6) & (P > 0.25*P.max())
        return len(set(np.round(np.degrees(np.arctan2(KY0[sh], KX0[sh])) % 180, 2)))
    return eg, seed, nmodes, (ny, nx, N)

HEX = make("hex"); SQ = make("sq")
QS = {"stripe": ("sq", [(1.0, 0.0)], 1), "square": ("sq", [(1.0, 0.0), (0.0, 1.0)], 2), "hex": ("hex", Mo.QV, 3)}

def e_state(kind, r, beta):
    cell, qs, nm = QS[kind]; eg, seed, nmodes, (ny, nx, N) = SQ if cell == "sq" else HEX
    eps = max(rc(beta) - r, 1e-4); best = (np.inf, None, None)
    for A in (0.5*np.sqrt(eps), 1.2*np.sqrt(eps), 2.0*np.sqrt(eps)):
        for q0 in (kc(beta), 0.85*kc(beta)):
            res = minimize(eg, seed(qs, beta, A, q0), args=(r, beta), jac=True, method="L-BFGS-B",
                           bounds=[(None, None)]*(3*N) + [(0.2, 1.8)], options=dict(maxiter=8000, maxcor=20, ftol=1e-15, gtol=1e-11))
            M = res.x[:-1].reshape(3, ny, nx)
            if nmodes(M) == nm and res.fun/N < best[0]: best = (res.fun/N, res.x[-1], M)
    return best

def point(p):
    beta, eps = p; r = rc(beta) - eps
    out = {"para": 0.0, "fm": -r*r/4 if r < 0 else 0.0}
    for k in ("stripe", "square", "hex"): out[k] = e_state(k, r, beta)[0]
    return p, out

if __name__ == "__main__":
    from multiprocessing import Pool
    if sys.argv[1] == "onset":      # effective gamma(90), gamma(120) from energies near onset vs Eq. (5)
        print("beta   r_c    k_c   | gamma90: Eq.(5)  energies(eps=0.005, 0.02) | gamma120: Eq.(5)  energies | winner at eps=0.02")
        rows = []
        for beta in (0.0, 0.5, 1.0, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5):
            row = dict(beta=beta)
            for eps in (0.005, 0.02):
                _, o = point((beta, eps)); row[eps] = o
                row[("g90", eps)] = 2*o["stripe"]/o["square"] - 1; row[("g120", eps)] = (3*o["stripe"]/o["hex"] - 1)/2
            w = min(("stripe", "square", "hex"), key=lambda k: row[0.02][k]); rows.append(row)
            print(f"{beta:.1f}  {rc(beta):.4f} {kc(beta):.4f} | {gamma(np.pi/2, beta):.4f}  {row[('g90',0.005)]:.4f} {row[('g90',0.02)]:.4f} | {gamma(2*np.pi/3, beta):.4f}  {row[('g120',0.005)]:.4f} {row[('g120',0.02)]:.4f} | {w}", flush=True)
        pickle.dump(rows, open("new/aniso_onset.pkl", "wb"))
    else:                            # phase scan in (beta, eps)
        pts = [(b, e) for b in np.round(np.linspace(0, 3.8, 39), 3) for e in np.round(np.concatenate([[0.005, 0.02, 0.05], np.linspace(0.1, 1.5, 15)]), 3)]
        with Pool(2) as pool: res = pool.map(point, pts, chunksize=4)
        pickle.dump(dict(res), open("new/aniso_scan.pkl", "wb")); print("done")
