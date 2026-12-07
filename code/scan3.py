"""Magnet phase scan with four candidates: uniform, stripe (helix), hexagon (SkX) on the hexagonal cell, square on the square cell.
usage: scan3.py OUT r0 r1 nr H0 H1 nH"""
import numpy as np, pickle, sys
from multiprocessing import Pool
from models import *
import sqcell as S
def point(p):
    r, H = p; m0 = uniform_root(r, 1, H)
    out = {"uni": (0.5*r*m0**2 + 0.25*m0**4 - H*m0, "uni", 0, m0)}
    for kind, phs in [("stripe", [0.0]), ("hex", [0.0, np.pi])]:
        best = None
        for ph in phs:
            for A in sorted(set([0.3, max(0.3, 0.9*m0)])):
                for q0 in (0.8, 1.0):
                    res = relax(mag_energy_grad, mag_seed(kind, r, H, q0, A=A, phase=ph), (r, H))
                    M = res.x[:-1].reshape(3, NY, NX); E = res.fun/N
                    if best is None or E < best[0]: best = (E, classify_field(M), res.x[-1], M[2].mean())
        out[kind] = best
    e, q, M = S.e_state("square", r, H, As=(0.08, 0.3, max(0.5, 0.9*m0)))
    if np.isfinite(e): out["square"] = (e, "square", q, M[2].mean())
    return p, out
if __name__ == "__main__":
    o = sys.argv[1]; r0, r1, nr, H0, H1, nH = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
    pts = [(r, H) for r in np.round(np.linspace(r0, r1, nr), 4) for H in np.round(np.linspace(H0, H1, nH), 4)]
    with Pool(2) as pool: res = pool.map(point, pts, chunksize=4)
    pickle.dump(dict(res), open(o, "wb")); print("done", o)
