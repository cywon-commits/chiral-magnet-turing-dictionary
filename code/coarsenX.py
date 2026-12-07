"""Same comparison as coarsen.py in the stripe regime X=4 of Fig. 5 (magnet H=0.06, T3 h_T=0.4, T2 h_T=0.1),
using the paper's scaling (tau = t*eps/X, noise 0.05 in A-hat units), 256^2 grid, 20-wavelength box, ETD1.
usage: python coarsenX.py MODEL X SEED"""
import sys, time, pickle, numpy as np
import turing3 as T
import coarsen as C

DTAU = 0.0125
TAUS = [20, 28, 40, 57, 80, 113, 160, 226, 320, 453, 600]

def setup(model, X):
    from corr11 import Magnet, Turing
    if model == "M":
        m = Magnet(X, 0.06); m0, u, H, r, D = m.m0, m.u, m.H, m.r, m.D
        mp, mz = r + u * m0**2, r + 3 * u * m0**2
        def Lf(kx, ky):
            L = C.L_mag(kx, ky, 0.0, D); k2 = kx**2 + ky**2
            L[..., 0, 0] = L[..., 1, 1] = -(mp + k2); L[..., 2, 2] = -(mz + k2); return L
        def NL(F):
            M = F.copy(); M[2] += m0
            R = -u * (M**2).sum(0) * M - r * M; R[2] += H
            R[0] += mp * F[0]; R[1] += mp * F[1]; R[2] += mz * F[2]
            return R
        return dict(Lf=Lf, NL=NL, obs=2, kc=m.q, tscale=m.tscale, ascale=m.ascale, sign=m.sign)
    if model == "T2": T.S1 = 0.0
    hT = 0.1 if model == "T2" else 0.4
    t = Turing(X, hT); P = t.P
    Lf = lambda kx, ky: C.L_tur(kx, ky, P["a"])
    def NL(F):
        uu, v, w = F
        return np.array([P["hT"] * uu**2 + P["s1"] * uu * w - uu**3, 0 * uu, P["s2"] * uu**2])
    return dict(Lf=Lf, NL=NL, obs=0, kc=T.KC, tscale=t.tscale, ascale=t.ascale, sign=t.sign)

def run(model, X, seed):
    S = setup(model, X); NG = C.NG
    Lb = C.NW * 2 * np.pi / S["kc"]; dt = DTAU / S["tscale"]
    E, P, vtop, KX, KY = C.propagators(S, NG, NG, Lb, Lb, dt)
    dh = C.noise_hat(seed, KX, KY, S["kc"])
    Fh = C.init_from(dh, vtop, S["obs"], S["sign"] * 0.05 * S["ascale"])
    st = C.stepper(S, E, P, (NG, NG))
    out = dict(model=model, X=X, seed=seed, taus=TAUS, xi=[], rho=[], snaps={})
    tau = 0.0
    for tt in TAUS:
        n = int(round((tt - tau) / DTAU))
        for _ in range(n): Fh = st(Fh)
        tau += n * DTAU
        uo = S["sign"] * np.fft.irfft2(Fh[S["obs"]], s=(NG, NG)) / S["ascale"]
        psi = C.director(uo); x, _ = C.xi_len(psi)
        out["xi"].append(x); out["rho"].append(C.defects(psi))
        if tt in (80, 600): out["snaps"][tt] = uo.astype(np.float16)
    return out

if __name__ == "__main__":
    model, X, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    t0 = time.time(); o = run(model, X, seed); o["wall"] = time.time() - t0
    pickle.dump(o, open(f"co/X_{model}_{X}_{seed}.pkl", "wb"))
    print("X", model, X, seed, f"{o['wall']:.0f}s", " ".join(f"{x:.2f}" for x in o["xi"]))
