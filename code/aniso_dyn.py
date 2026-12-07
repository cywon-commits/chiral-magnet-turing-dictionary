"""Relaxational dynamics of the easy-plane chiral magnet at zero field from random noise (ETD1), periodic box.
usage: aniso_dyn.py TAG beta eps WX WY NX NY seed TAUMAX"""
import sys, pickle, numpy as np, aniso as A, coarsen as C
tag, beta, eps = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); WX, WY = float(sys.argv[4]), float(sys.argv[5])
NX, NY, seed, TAU = int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), float(sys.argv[9])
r = A.rc(beta) - eps; kc = A.kc(beta); lam = 2*np.pi/kc
def Lf(kx, ky):
    L = C.L_mag(kx, ky, r); L[..., 2, 2] -= beta; return L
S = dict(Lf=Lf, NL=lambda F: -(F**2).sum(0)*F, obs=2, kc=kc, eps=eps)
dt = 0.05/eps; E, P, vtop, KX, KY = C.propagators(S, NX, NY, WX*lam, WY*lam, dt); st = C.stepper(S, E, P, (NY, NX))
rng = np.random.default_rng(seed); F0 = 1e-3*rng.standard_normal((3, NY, NX)); Fh = np.fft.rfft2(F0, axes=(-2, -1))
snaps = []; n = int(TAU/0.05)
for i in range(n + 1):
    if i % (n//8) == 0: snaps.append((i*0.05, np.fft.irfft2(Fh, s=(NY, NX), axes=(-2, -1)).astype(np.float32)))
    Fh = st(Fh)
pickle.dump(dict(beta=beta, eps=eps, r=r, WX=WX, WY=WY, snaps=snaps), open(f"new/{tag}.pkl", "wb")); print("done", tag)
