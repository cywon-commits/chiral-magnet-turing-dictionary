import numpy as np, coarsen as C, test_rates as R
from scipy.optimize import brentq
r = C.PVA/C.Q2A
print("onset check of the design (q=%.4f): eps_hat, gamma90, gamma120"%C.Q2A)
for eh in (0.003,0.01):
    S=C.setup("T2a",eh); print(eh, "%.3f %.3f"%(R.measure(S,90,tau_relax=120), R.measure(S,60,tau_relax=120)), flush=True)
def g(q, eh, th):
    C.Q2A, C.PVA = q, q*r; return R.measure(C.setup("T2a",eh), th)
target = R.measure(C.setup("M",0.1),60); print("magnet gamma120 at eps_hat=0.1:", target)
q = brentq(lambda q: g(q,0.1,60)-target, 0.3, 1.1, xtol=1e-3); print("retuned q=%.4f pv=%.4f"%(q,q*r))
print("T2b at 0.1: gamma90=%.3f gamma120=%.3f"%(g(q,0.1,90), g(q,0.1,60)))
