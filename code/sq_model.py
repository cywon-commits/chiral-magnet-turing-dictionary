"""4-species Turing model designed for stable SQUARES (gamma(90)<1), breaking 2-species rigidity.
 u_t = lap u + a u - v + s1 u w - u^3
 v_t = d lap v + b u - c v                       (core: turing3, k_c = KC)
 w_t = Dw lap w + al w - z + s2 u^2              (mediator pair: stable, response peaked at |q| ~ sqrt2 k_c)
 z_t = Dz lap z + be w - ga z
"""
import numpy as np, sys, pickle, time
from turing3 import B, C, D, AC, KC
from scipy.optimize import brentq
PAIR=dict(Dw=0.2,Dz=5.0,ga=2.0,al=0.7,be=5.0)   # in k_c units
S_DES=0.149
def params(a=AC,S=S_DES,s1=-1.0):
    return dict(a=a,b=B,c=C,d=D,Dw=PAIR["Dw"]/KC**2,Dz=PAIR["Dz"]/KC**2,al=PAIR["al"],be=PAIR["be"],ga=PAIR["ga"],
                s1=s1,s2=S/s1)
def kin(U,P):
    u,v,w,z=U
    return np.array([P["a"]*u-v+P.get("hT",0.0)*u**2+P["s1"]*u*w-u**3, P["b"]*u-P["c"]*v,
                     P["al"]*w-z+P["s2"]*u**2, P["be"]*w-P["ga"]*z])
def Lk(k,P):
    J=np.array([[P["a"],-1,0,0],[P["b"],-P["c"],0,0],[0,0,P["al"],-1],[0,0,P["be"],-P["ga"]]],float)
    return J-k*k*np.diag([1.0,P["d"],P["Dw"],P["Dz"]])
def ae(P,theta,eps=1e-3):
    Pc=dict(P,a=AC); M=Lk(KC,Pc)
    w_,V=np.linalg.eig(M); e=np.real(V[:,np.argmax(w_.real)]); e/=e[0]
    wl,W=np.linalg.eig(M.T); ed=np.real(W[:,np.argmax(wl.real)]); ed/=ed@e
    F=lambda x: kin(x.reshape(4,1),Pc).ravel()
    q=lambda zz: 0.5*(F(eps*zz)+F(-eps*zz))/eps**2
    Q=lambda x,y: 0.25*(q(x+y)-q(x-y)); Cf=lambda x:(F(eps*x)-F(-eps*x)-2*eps*(Lk(0,Pc)@x))/(2*eps**3)
    Qee=Q(e,e); Pm=np.eye(4)-np.outer(e,ed)
    def sl(k,src):
        Mk=Lk(k,Pc); return -np.linalg.pinv(Mk)@(Pm@src) if abs(k-KC)<1e-9 else -np.linalg.solve(Mk,src)
    Ce=ed@Cf(e); W0=sl(0,2*Qee); W2=sl(2*KC,Qee)
    Qm=KC*np.sqrt(2*(1-np.cos(theta))); Qp=KC*np.sqrt(2*(1+np.cos(theta)))
    Ns=3*Ce+2*ed@Q(e,W0)+2*ed@Q(e,W2)
    Nc=6*Ce+2*ed@Q(e,W0)+2*ed@Q(e,sl(Qm,2*Qee))+2*ed@Q(e,sl(Qp,2*Qee))
    return Ns,Nc,2*ed@Qee,e,ed
if __name__=="__main__" and len(sys.argv)==1:
    P=params()
    ks=np.linspace(0,3*KC,601); lam=[np.max(np.linalg.eigvals(Lk(k,P)).real) for k in ks]
    print("max growth at a_c over k:",max(lam), "at k/kc=",ks[np.argmax(lam)]/KC)
    for t in (30,45,60,90,120):
        Ns,Nc,gT,e,ed=ae(P,np.radians(t)); print(t,"gamma=",round(Nc/Ns,4),"Ns=",round(Ns,4),"gT=",gT)
