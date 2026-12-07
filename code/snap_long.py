"""Long-time same-noise comparison at X=4: magnet vs 3-species (gamma=13/8) vs 2-species (gamma=2) Turing."""
import sys, pickle, time, numpy as np
import turing3
which=sys.argv[1]; X=float(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 7
if which=="tur2": turing3.S1=0.0
import snap
taus=[5,10,20,40,80,160,320,600]
t0=time.time()
HT=0.1 if which=="tur2" else 0.4
res=snap.run_magnet(X,0.06,taus,seed) if which=="mag" else snap.run_turing(X,HT,taus,seed)
pickle.dump(dict(taus=taus,f=res),open(f"long_{which}_{X}_{seed}.pkl","wb")); print(which,X,seed,"done",round(time.time()-t0))
