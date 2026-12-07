import pickle, numpy as np, turing3
turing3.S1 = 0.0
import snap
taus=[5,10,20,40,80]
res=snap.run_turing(0.5,0.1,taus,7)
pickle.dump(dict(taus=taus,f=res),open("new/snap_tur2_0.5.pkl","wb")); print("done")
