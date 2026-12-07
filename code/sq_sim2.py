"""Square-pattern robustness runs. usage: sq_sim2.py TAG S s seed T [F] [HT] [NOISE] [INIT] [NW]"""
import numpy as np, sys, pickle, time
from sq_model import params, kin, Lk, KC, AC
from scipy.optimize import brentq
TAG=sys.argv[1]; S=float(sys.argv[2]); s_target=float(sys.argv[3]); seed=int(sys.argv[4]); T=float(sys.argv[5])
F=float(sys.argv[6]) if len(sys.argv)>6 else 1.0; HT=float(sys.argv[7]) if len(sys.argv)>7 else 0.0
NOISE=float(sys.argv[8]) if len(sys.argv)>8 else 0.0; INIT=sys.argv[9] if len(sys.argv)>9 else "noise"; NW=int(sys.argv[10]) if len(sys.argv)>10 else 10
P0=params(S=max(S,1e-12)); P0["Dw"]*=F; P0["Dz"]*=F; P0["hT"]=HT
a=brentq(lambda a: np.max(np.linalg.eigvals(Lk(KC,dict(P0,a=a))).real)-s_target, AC-0.2, AC+1.0)
P=dict(P0,a=a)
NG=16*NW; L=NW*2*np.pi/KC
k=2*np.pi*np.fft.fftfreq(NG,L/NG); KX,KY=np.meshgrid(k,k); K2=KX**2+KY**2
dt=0.1; Ds=np.array([1.0,P["d"],P["Dw"],P["Dz"]]); den=np.array([1+dt*Di*K2 for Di in Ds])
rng=np.random.default_rng(seed); U=np.zeros((4,NG,NG)); U[0]=1e-3*rng.standard_normal((NG,NG))
X=np.arange(NG)*L/NG; XX,YY=np.meshgrid(X,X)
if INIT=="stripe": U[0]+=0.15*np.cos(KC*XX)
if INIT=="square": U[0]+=0.1*(np.cos(KC*XX)+np.cos(KC*YY))
def mom(u):
    v=u-u.mean(); m2=(v*v).mean(); return np.sqrt(m2), (v**3).mean()/m2**1.5, (v**4).mean()/m2**2
hist=[]; snaps=[]; t0=time.time(); nst=int(T/dt); rec=max(1,nst//6); blow=False
for n in range(nst+1):
    if n%rec==0: snaps.append((n*dt,U[0].copy()))
    if n%100==0:
        r,sk,ku=mom(U[0]); hist.append((n*dt,r,sk,ku))
        if not np.isfinite(r) or r>50: blow=True; break
    R=kin(U,P); U=U+dt*R
    if NOISE>0: U[0]+=NOISE*np.sqrt(dt)*rng.standard_normal((NG,NG))
    U=np.real(np.fft.ifft2(np.fft.fft2(U)/den))
snaps.append((n*dt,U[0].copy()))
pickle.dump(dict(S=S,s=s_target,F=F,HT=HT,NOISE=NOISE,INIT=INIT,a=a,snaps=snaps,hist=np.array(hist),blow=blow,L=L,NG=NG),open(f"runs/{TAG}.pkl","wb"))
print("done",TAG,round(time.time()-t0),"blow" if blow else "", hist[-1])
