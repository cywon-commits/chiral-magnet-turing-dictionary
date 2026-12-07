import numpy as np, pickle, sys
from scipy.optimize import brentq
from tmodel import turing_params, e_state
from reduce import ae_boundaries
rows=[]
for H in [0.03,0.05,0.08,0.12,0.2]:
    # hex-stripe
    f=lambda r: e_state(turing_params(r,H),"hex")-e_state(turing_params(r,H),"stripe")
    rs=np.linspace(1-40*H*H-0.02,1.0,16); vals=[f(r) for r in rs]
    for i in range(len(rs)-1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and np.sign(vals[i])!=np.sign(vals[i+1]):
            rc=brentq(f,rs[i],rs[i+1],xtol=1e-7); P=turing_params(rc,H)
            rows.append(dict(H=H,tag="hs",r=rc,X=P["X_mag"])); print("hs",H,rc,P["X_mag"],flush=True)
    # uniform-hex by predicate bisection
    pred=lambda r: e_state(turing_params(r,H),"hex")< -1e-14
    a,b=None,1.02
    for r in np.linspace(1.0,1-40*H*H-0.05,40):
        if pred(r): a=r; break
    for _ in range(30):
        mid=0.5*(a+b)
        if pred(mid): a=mid
        else: b=mid
    rc=0.5*(a+b); P=turing_params(rc,H); rows.append(dict(H=H,tag="uh",r=rc,X=P["X_mag"])); print("uh",H,rc,P["X_mag"],flush=True)
pickle.dump(rows,open("tbnd.pkl","wb"))
