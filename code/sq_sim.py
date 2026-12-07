import numpy as np, sys, pickle, time
from sq_model import params, kin, Lk, KC, AC
from scipy.optimize import brentq
S=float(sys.argv[1]); s_target=float(sys.argv[2]); seed=int(sys.argv[3]); NW=int(sys.argv[4]) if len(sys.argv)>4 else 12
P0=params(S=S) if S!=0 else params(S=1e-12)
a=brentq(lambda a: np.max(np.linalg.eigvals(Lk(KC,dict(P0,a=a))).real)-s_target, AC-0.1, AC+0.3)
P=dict(P0,a=a); import os
P["hT"]=float(os.environ.get("HT","0")); INIT=os.environ.get("INIT","noise"); TAG=os.environ.get("TAG","")
NG=16*NW//1; NG=max(128,NG - NG%2); L=NW*2*np.pi/KC
k=2*np.pi*np.fft.fftfreq(NG,L/NG); KX,KY=np.meshgrid(k,k); K2=KX**2+KY**2
dt=0.1; Ds=np.array([1.0,P["d"],P["Dw"],P["Dz"]])
den=np.array([1+dt*Di*K2 for Di in Ds])
rng=np.random.default_rng(seed); U=np.zeros((4,NG,NG)); U[0]=1e-3*rng.standard_normal((NG,NG))
X=np.arange(NG)*L/NG; XX,YY=np.meshgrid(X,X)
if INIT=="stripe": U[0]+=0.15*np.cos(KC*XX)
T=float(sys.argv[5]) if len(sys.argv)>5 else 40/s_target
hist=[]; snaps=[]; t0=time.time(); nst=int(T/dt); rec=nst//8
for n in range(nst+1):
    if n%rec==0: snaps.append((n*dt,U[0].copy()))
    if n%200==0: hist.append((n*dt,U[0].std()))
    R=kin(U,P); U=np.real(np.fft.ifft2(np.fft.fft2(U+dt*R)/den))
pickle.dump(dict(S=S,s=s_target,a=a,snaps=snaps,hist=hist,L=L,NG=NG,hT=P["hT"],init=INIT),open(f"sq_{S}_{s_target}_{seed}{TAG}.pkl","wb"))
print("done",S,s_target,seed,time.time()-t0, "rms",U[0].std())
