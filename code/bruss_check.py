"""Check generic AE machinery vs Verdasca et al. (1992) Brusselator g,h (eq.5); gamma(120)=h/g."""
import numpy as np
from scipy.optimize import minimize_scalar
def make(A,Dx,Dy):
    Bc=(1+A*np.sqrt(Dx/Dy))**2; kc=np.sqrt(A/np.sqrt(Dx*Dy))
    def kin(U,B):
        x,y=U; X=A+x; Y=B/A+y
        return np.array([A-(B+1)*X+X*X*Y, B*X-X*X*Y])
    def Lk(k,B): return np.array([[B-1,A*A],[-B,-A*A]])-k*k*np.diag([Dx,Dy])
    return Bc,kc,kin,Lk
def ae(A,Dx,Dy,theta=2*np.pi/3,eps=1e-3):
    Bc,kc,kin,Lk=make(A,Dx,Dy)
    M=Lk(kc,Bc); w,V=np.linalg.eig(M); i=np.argmax(w.real); e=np.real(V[:,i]); e/=e[0]
    wl,W=np.linalg.eig(M.T); j=np.argmax(wl.real); ed=np.real(W[:,j]); ed/=ed@e
    F=lambda x: kin(x,Bc)
    q=lambda z: 0.5*(F(eps*z)+F(-eps*z)-2*F(0*z))/eps**2
    Q=lambda x,y: 0.25*(q(x+y)-q(x-y))
    Cf=lambda x: (F(eps*x)-F(-eps*x)-2*eps*(Lk(0,Bc)@x))/(2*eps**3)
    Qee=Q(e,e); P=np.eye(2)-np.outer(e,ed)
    def slave(k,src):
        Mk=Lk(k,Bc)
        return -np.linalg.pinv(Mk)@(P@src) if abs(k-kc)<1e-9 else -np.linalg.solve(Mk,src)
    C=ed@Cf(e); W0=slave(0,2*Qee); W2=slave(2*kc,Qee)
    Qm=kc*np.sqrt(2*(1-np.cos(theta))); Qp=kc*np.sqrt(2*(1+np.cos(theta)))
    Ns=3*C+2*ed@Q(e,W0)+2*ed@Q(e,W2)
    Nc=6*C+2*ed@Q(e,W0)+2*ed@Q(e,slave(Qm,2*Qee))+2*ed@Q(e,slave(Qp,2*Qee))
    return Ns,Nc,2*ed@Qee
def verdasca(A,eta):
    x=A*eta
    g=(38*x+5*x**2-8-8*x**3)/(9*A**3*eta*(1+x)); h=(5*x+7*x**2-3-3*x**3)/(A**3*eta*(1+x))
    return g,h
for A,Dx,Dy,lab in [(4.5,7,56,"set I"),(2,4,20,"set II"),(3,1,9,"A eta=1 (codim-2)"),(2,1,4,"A eta=1"),(4,1,9,"A eta=4/3")]:
    eta=np.sqrt(Dx/Dy); Ns,Nc,gT=ae(A,Dx,Dy); g,h=verdasca(A,eta)
    Ns90,Nc90,_=ae(A,Dx,Dy,np.pi/2)
    print(f"{lab:18s} A·eta={A*eta:.3f}  ours gamma120={Nc/Ns:.5f}  Verdasca h/g={h/g:.5f}   gamma90={Nc90/Ns90:.5f}  gT={gT:.3e}")
