import numpy as np, pickle
from boundary import e_state, lin
from reduce import reduce_coeffs, f_hex, f_str
from scipy.optimize import brentq
out={}
for model,H in [("mag",0.03),("sh",0.01),("mag",0.08),("sh",0.04)]:
    rows=[]
    for X in [-0.04,0.0,0.3,0.8,1.5,2.5,4.0,6.0]:
        # find r giving this X
        f=lambda r: reduce_coeffs(lin(model,r,H))["X"]-X
        lo,hi=(0.2,1.0) if model=="mag" else (-0.6,0.0)
        try: r=brentq(f,lo,hi)
        except ValueError: continue
        L=lin(model,r,H); R=reduce_coeffs(L)
        Es=R["k3"]**4/(128*R["qs"]**3); As=R["k3"]/(4*R["qs"])
        eu=e_state(model,r,H,"uni"); eh=e_state(model,r,H,"hex"); es=e_state(model,r,H,"stripe")
        rows.append(dict(X=X,r=r,gamma=R["gamma"],Es=Es,Fh=(eh-eu)/Es if np.isfinite(eh) else np.nan,Fs=(es-eu)/Es if np.isfinite(es) else np.nan,epshat=R["epshat"]))
        print(model,H,f"X={X:5.2f} r={r:.5f} gamma={R['gamma']:.3f} E*={Es:.3e}  Fhex num={rows[-1]['Fh']:+.4f} AE={f_hex(X,R['gamma']):+.4f} | Fstr num={rows[-1]['Fs']:+.4f} AE={f_str(X):+.4f}",flush=True)
    out[(model,H)]=rows
pickle.dump(out,open("corr.pkl","wb"))
