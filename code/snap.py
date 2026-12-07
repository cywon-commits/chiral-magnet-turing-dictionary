"""Same scaled initial noise -> magnet (model A) and 3-species Turing on a 10-wavelength periodic box.
Compare sign*field/ascale at equal AE time tau = t*tscale."""
import numpy as np, sys, pickle, time
from corr11 import Magnet, Turing
from turing3 import kinetics, KC as KCT
NG=128; NW=10; Ls=NW*2*np.pi            # box in units of 1/k_c
ks=2*np.pi*np.fft.fftfreq(NG,Ls/NG)     # scaled wavenumbers
KX,KY=np.meshgrid(ks,ks); K2=KX**2+KY**2; KA=np.sqrt(K2)+1e-30
def noise(seed=1,amp=0.05):
    rng=np.random.default_rng(seed); z=np.fft.fft2(rng.standard_normal((NG,NG)))
    z*=np.exp(-((np.sqrt(K2)-1)/0.25)**2); d=np.real(np.fft.ifft2(z)); return amp*d/d.std()   # in Â units
def run_magnet(X,H,taus,seed):
    m=Magnet(X,H); q=m.q; c,s=m.L["c"],m.L["s"]
    d=m.sign*noise(seed)*m.ascale; dh=np.fft.fft2(d)
    M=np.zeros((3,NG,NG)); M[2]=m.m0+c*d
    zx,zy=-KY/KA,KX/KA                     # ẑ×k̂
    M[0]=np.real(np.fft.ifft2(1j*s*zx*dh)); M[1]=np.real(np.fft.ifft2(1j*s*zy*dh))
    Kx,Ky=q*KX,q*KY; Kp2=Kx**2+Ky**2; dt=m.dt
    Mop=np.zeros((NG,NG,3,3),complex)
    for i in range(3): Mop[...,i,i]=1+dt*(m.r+Kp2)
    cr=np.zeros((NG,NG,3,3)); cr[...,0,2]=Ky; cr[...,1,2]=-Kx; cr[...,2,0]=-Ky; cr[...,2,1]=Kx
    Minv=np.linalg.inv(Mop+dt*2*m.D*1j*cr)
    out=[]; t=0.0
    for tau in taus:
        n=int(round((tau/m.tscale-t)/dt))
        for _ in range(n):
            M2=(M**2).sum(0); Nl=m.u*M2*M; Nl[2]-=m.H
            rhs=np.moveaxis(np.fft.fft2(M-dt*Nl),0,-1)[...,None]
            M=np.real(np.fft.ifft2(np.moveaxis((Minv@rhs)[...,0],-1,0)))
        t+=n*dt; out.append(m.sign*(M[2]-m.m0)/(c*m.ascale))
    return out
def run_turing(X,hT,taus,seed,dt=0.1):
    T=Turing(X,hT); P=T.P
    d=T.sign*noise(seed)*T.ascale
    U=np.array([ei*d for ei in T.e])
    den=[1+dt*dd*(KCT**2)*K2 for dd in (1.0,P["d"],P["dw"])]
    out=[]; t=0.0
    for tau in taus:
        n=int(round((tau/T.tscale-t)/dt))
        for _ in range(n):
            R=kinetics(U,P)
            U=np.array([np.real(np.fft.ifft2(np.fft.fft2(U[i]+dt*R[i])/den[i])) for i in range(3)])
        t+=n*dt; out.append(T.sign*U[0]/T.ascale)
    return out
if __name__=="__main__":
    which,X=sys.argv[1],float(sys.argv[2]); taus=[5,10,20,40,80]
    t0=time.time()
    res=run_magnet(X,0.06,taus,7) if which=="mag" else run_turing(X,0.4,taus,7)
    pickle.dump(dict(taus=taus,f=res),open(f"snap_{which}_{X}.pkl","wb")); print(which,X,"done",time.time()-t0)
