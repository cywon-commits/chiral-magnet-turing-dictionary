"""Four-species square-pattern run on a rectangular periodic box of arbitrary (non-commensurate) size.
usage: sq_box.py TAG WX WY NX NY seed T [S] [eps]   (WX, WY = box sides in wavelengths)"""
import numpy as np, sys, pickle, time
from sq_model import params, kin, Lk, KC, AC
from scipy.optimize import brentq
TAG=sys.argv[1]; WX,WY=float(sys.argv[2]),float(sys.argv[3]); NX,NY=int(sys.argv[4]),int(sys.argv[5]); seed=int(sys.argv[6]); T=float(sys.argv[7])
S=float(sys.argv[8]) if len(sys.argv)>8 else 0.149; s_target=float(sys.argv[9]) if len(sys.argv)>9 else 0.02
P0=params(S=S); P0["hT"]=0.0
a=brentq(lambda a: np.max(np.linalg.eigvals(Lk(KC,dict(P0,a=a))).real)-s_target, AC-0.2, AC+1.0); P=dict(P0,a=a)
lam=2*np.pi/KC; Lx,Ly=WX*lam,WY*lam
kx=2*np.pi*np.fft.fftfreq(NX,Lx/NX); ky=2*np.pi*np.fft.fftfreq(NY,Ly/NY); KX,KY=np.meshgrid(kx,ky); K2=KX**2+KY**2
dt=0.1; Ds=np.array([1.0,P["d"],P["Dw"],P["Dz"]]); den=np.array([1+dt*Di*K2 for Di in Ds])
rng=np.random.default_rng(seed); U=np.zeros((4,NY,NX)); U[0]=1e-3*rng.standard_normal((NY,NX))
snaps=[]; t0=time.time(); nst=int(T/dt); rec=max(1,nst//6)
for n in range(nst+1):
    if n%rec==0: snaps.append((n*dt,U[0].astype(np.float32)))
    if n%2000==0 and not np.isfinite(U[0]).all(): break
    U=U+dt*kin(U,P); U=np.real(np.fft.ifft2(np.fft.fft2(U)/den))
snaps.append((n*dt,U[0].astype(np.float32)))
pickle.dump(dict(S=S,s=s_target,WX=WX,WY=WY,NX=NX,NY=NY,snaps=snaps,KC=KC),open(f"new/{TAG}.pkl","wb")); print("done",TAG,round(time.time()-t0))
