"""AE stability map of squares: vs coupling S and pair length scale f (D_w, D_z -> f*D)."""
import numpy as np, pickle
from sq_model import params, ae, KC
from sq_pair import Kpair
PH=np.radians(np.linspace(1,89,45))
def metrics(S,f):
    P=params(S=S); P["Dw"]*=f; P["Dz"]*=f
    Ns,Nc90,_,_,_=ae(P,np.pi/2)
    if Ns>=0: return dict(ok=False,Ns=Ns)
    g=lambda t: ae(P,t)[1]/Ns
    g90=Nc90/Ns; g120=g(2*np.pi/3)
    marg=min((g(p)+g(np.pi/2-p))/(1+g90)-1 for p in PH)
    return dict(ok=True,Ns=Ns,g90=g90,g120=g120,marg=marg,sqhex=g120-(1+3*g90)/4)
if __name__=="__main__":
    Ss=np.linspace(0,0.4,41); fs=np.linspace(0.4,2.0,33)
    M={}
    for S in Ss:
        for f in fs: M[(round(S,4),round(f,4))]=metrics(S,f)
    pickle.dump(dict(Ss=Ss,fs=fs,M=M),open("sq_map.pkl","wb"))
    # peak position of kernel vs f
    for f in (0.5,1,1.5,2):
        q=np.linspace(0.01,3,3000); K=[Kpair(x*x,0.7,5,2,0.2*f,5*f) for x in q]; print("f",f,"peak q/kc",q[np.argmax(K)])
    for S in (0.05,0.1,0.149,0.2,0.3):
        m=metrics(S,1.0); print(S,{k:round(v,3) if isinstance(v,float) else v for k,v in m.items()})
