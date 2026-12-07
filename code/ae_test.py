"""Reliability of the amplitude equation for gamma(90) at finite field: effective gamma(90) from full energy minimization,
gamma_eff = 2 (E_stripe-E_uni)/(E_square-E_uni) - 1, versus the onset value with slaved modes (ae_vec)."""
import numpy as np, pickle
from scipy.optimize import brentq
import sqcell as S, ae_vec as A
from reduce import mag_linear
from models import uniform_root
rows = []
for H in (0.03, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20):
    rc = brentq(lambda r: mag_linear(r, H)["lam"], 0.0, 1.0)
    Lf, Q, C, kc, m0 = A.magnet(rc, H); g_on = A.coeffs(Lf, Q, C, kc, np.pi/2)["gamma"]; g_bare = A.coeffs(Lf, Q, C, kc, np.pi/2, False)["gamma"]
    for eps in (0.005, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8):
        try: r = brentq(lambda r: -mag_linear(r, H)["lam"] - eps, rc - 0.95, rc)
        except ValueError: continue
        mu = uniform_root(r, 1, H); eu = 0.5*r*mu**2 + 0.25*mu**4 - H*mu
        es = S.e_state("stripe", r, H, As=(0.5*np.sqrt(eps), np.sqrt(eps), 0.3))[0]; eq = S.e_state("square", r, H, As=(0.4*np.sqrt(eps), 0.8*np.sqrt(eps), 0.3))[0]
        ge = 2*(es-eu)/(eq-eu) - 1 if np.isfinite(es) and np.isfinite(eq) else np.nan
        rows.append(dict(H=H, eps=eps, r=r, g_eff=ge, g_on=g_on, g_bare=g_bare, es=es, eq=eq, eu=eu))
        print(f"H={H:.2f} eps={eps:.3f} r={r:+.4f}  gamma90: energies {ge:.3f} | AE onset (slaved) {g_on:.3f} | bare {g_bare:.3f}   E_sq-E_st={eq-es:+.3e}", flush=True)
pickle.dump(rows, open("new/ae_test.pkl", "wb"))
