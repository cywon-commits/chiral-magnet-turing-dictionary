"""Direct test of gamma(90): decay/growth rate of a perpendicular mode on a saturated stripe, one-wavelength square cell."""
import sys, numpy as np, importlib
import coarsen as C, coarsenX as CX, turing3 as T, ae_vec as A
from corr11 import Magnet, Turing
def measure(S, eps, n=24, tau_relax=60, tau_meas=30):
    Lx = 2*np.pi/S["kc"]; dt = 0.02/eps
    E,P,vtop,KX,KY = C.propagators(S,n,n,Lx,Lx,dt); st = C.stepper(S,E,P,(n,n))
    dh = np.zeros(KX.shape,complex); dh[0,1] = n*n*0.02
    Fh = C.init_from(dh,vtop,S["obs"],1.0)
    for _ in range(int(tau_relax/0.02)): Fh = st(Fh)
    As = np.abs(Fh[S["obs"]][0,1])
    d2 = np.zeros(KX.shape,complex); d2[1,0] = As*1e-4
    Fh = Fh + C.init_from(d2,vtop,S["obs"],1.0)
    ts, a = [], []
    for i in range(int(tau_meas/0.02)):
        Fh = st(Fh)
        if i % 50 == 0: ts.append(i*0.02); a.append(np.abs(Fh[S["obs"]][1,0]))
    ts, a = np.array(ts), np.array(a); h = len(ts)//3
    return np.polyfit(ts[h:], np.log(a[h:]), 1)[0]     # in units of eps (tau = eps t)
for name, mk in [("M 0.03", lambda X: ("M", X, 0.03)), ("M 0.06", lambda X: ("M", X, 0.06)), ("T3 0.4", lambda X: ("T3", X, 0.4)), ("T2 0.1", lambda X: ("T2", X, 0.1))]:
    for X in (0.8, 2.6, 4.0):
        m, X, f = mk(X)
        T.S1 = 0.0 if m == "T2" else -3.0
        if m == "M":
            mm = Magnet(X, f); eps = mm.eps; Lf,Q,Cc,kc,m0 = A.magnet(mm.r, f)
        else:
            tt = Turing(X, f); eps = tt.eps; Lf,Q,Cc,kc = A.turing(tt.P["a"], hT=f, s1=T.S1)
        S = CX.setup(m, X) if (m, f) in (("M",0.06),("T3",0.4),("T2",0.1)) else None
        if S is None:   # magnet at another field: build by hand
            import types
            def setupM(X, H):
                mmm = Magnet(X, H); m0, u, r, D = mmm.m0, mmm.u, mmm.r, mmm.D; mp, mz = r+u*m0**2, r+3*u*m0**2
                def Lf2(kx, ky):
                    L = C.L_mag(kx, ky, 0.0, D); k2 = kx**2+ky**2
                    L[...,0,0] = L[...,1,1] = -(mp+k2); L[...,2,2] = -(mz+k2); return L
                def NL(F):
                    M = F.copy(); M[2] += m0; R = -u*(M**2).sum(0)*M - r*M; R[2] += H
                    R[0] += mp*F[0]; R[1] += mp*F[1]; R[2] += mz*F[2]; return R
                return dict(Lf=Lf2, NL=NL, obs=2, kc=mmm.q)
            S = setupM(X, f)
        g_full = A.coeffs(Lf,Q,Cc,kc,np.pi/2)["gamma"]; g_bare = A.coeffs(Lf,Q,Cc,kc,np.pi/2,False)["gamma"]
        s = measure(S, eps)
        print(f"{name}  X={X:3.1f} eps={eps:.4f}  measured sigma90/eps={s:+.3f} -> gamma90={1-s:.3f} | AE with slaved {g_full:.3f} | without {g_bare:.3f}", flush=True)
