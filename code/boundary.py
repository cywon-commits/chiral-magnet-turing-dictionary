"""Precise phase boundaries near onset by bisection (fixed field, vary r)."""
import numpy as np, sys, pickle
from scipy.optimize import brentq
from models import *
from reduce import *


def e_state(model, r, H, kind):
    if kind == "uni":
        if model == "mag":
            m0 = uniform_root(r, 1.0, H); return 0.5 * r * m0**2 + 0.25 * m0**4 - H * m0
        p0 = uniform_root(r + 1, 1.0, H); return 0.5 * (r + 1) * p0**2 + 0.25 * p0**4 - H * p0
    best = np.inf
    phases = [0.0] if kind == "stripe" else [0.0, np.pi]
    for ph in phases:
        for A in (0.08, 0.25):
            for q0 in ((1.0,) if model == "sh" else (0.9, 1.0)):
                if model == "mag":
                    x0 = mag_seed(kind, r, H, q0, A=A, phase=ph); fun = mag_energy_grad
                else:
                    x0 = sh_seed(kind, r, H, q0, A=A, phase=ph); fun = sh_energy_grad
                res = relax(fun, x0, (r, H))
                F = res.x[:-1].reshape((3, NY, NX) if model == "mag" else (NY, NX))
                if classify_field(F, tol=1e-4) == kind and res.fun / N < best:
                    best = res.fun / N
    return best


def find(model, H, pair, lo, hi, n=60):
    a, b = pair
    f = lambda r: e_state(model, r, H, a) - e_state(model, r, H, b)
    rs = np.linspace(lo, hi, n)
    vals = [f(r) for r in rs]
    out = []
    for i in range(n - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and np.sign(vals[i]) != np.sign(vals[i + 1]):
            out.append(brentq(f, rs[i], rs[i + 1], xtol=1e-7))
    return out


def lin(model, r, H):
    return mag_linear(r, H) if model == "mag" else sh_linear(r, H)


if __name__ == "__main__":
    model = sys.argv[1]
    Hs = [float(x) for x in sys.argv[2].split(",")]
    rows = []
    for H in Hs:
        if model == "mag":
            lo, hi = 1.0 - 40 * H * H - 0.02, 1.0 + 0.01
        else:
            lo, hi = -40 * H * H - 0.02, 0.01
        for pair, tag in [(("hex", "stripe"), "hs"), (("hex", "uni"), "uh")]:
            for rc in find(model, H, pair, lo, hi, n=16):
                L = lin(model, rc, H); R = reduce_coeffs(L)
                Xuh, Xhs = ae_boundaries(R["gamma"])
                rows.append(dict(model=model, H=H, tag=tag, r=rc, **R, Xuh=Xuh, Xhs=Xhs, c=L["c"], s=L["s"]))
                print(model, H, tag, f"r={rc:.6f} X={R['X']:.4f} gamma={R['gamma']:.3f} AE: Xuh={Xuh:.4f} Xhs={Xhs:.4f} epshat={R['epshat']:.4f}", flush=True)
    pickle.dump(rows, open(f"bnd_{model}_{sys.argv[3] if len(sys.argv)>3 else 'a'}.pkl", "wb"))
