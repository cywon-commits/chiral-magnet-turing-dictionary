"""Direct measurement at H=0 (g=0) of the decay rate of a second mode on a saturated stripe:
sigma/eps = 1 - gamma(theta) for theta = 90 (square cell) and 120 (hexagonal cell)."""
import sys, numpy as np, coarsen as C
def measure(S, theta, n=32, tau_relax=80, tau_meas=10, dtau=0.02):
    lam = 2*np.pi/S["kc"]; dt = dtau/S["eps"]
    if theta == 90: Lx, Ly, m1, m2, ny = lam, lam, (0,1), (1,0), n
    else: Lx, Ly, m1, m2, ny = 2*lam, 2*lam/np.sqrt(3), (0,2), (1,1), n      # k1=(kc,0), k2=(kc/2, sqrt3 kc/2) = 60 deg
    nx = n if theta == 90 else 2*n; ny = n
    E,P,vtop,KX,KY = C.propagators(S,nx,ny,Lx,Ly,dt); st = C.stepper(S,E,P,(ny,nx))
    dh = np.zeros(KX.shape,complex); dh[m1] = nx*ny*0.02
    Fh = C.init_from(dh,vtop,S["obs"],1.0)
    for _ in range(int(tau_relax/dtau)): Fh = st(Fh)
    As = np.abs(Fh[S["obs"]][m1]); d2 = np.zeros(KX.shape,complex); d2[m2] = As*1e-3
    Fh = Fh + C.init_from(d2,vtop,S["obs"],1.0)
    ts, a = [], []
    for i in range(int(tau_meas/dtau)):
        Fh = st(Fh)
        if i % 10 == 0: ts.append(i*dtau); a.append(np.abs(Fh[S["obs"]][m2]))
    ts, a = np.array(ts), np.array(a); h = len(ts)//3
    return 1 - np.polyfit(ts[h:], np.log(a[h:]), 1)[0]
if __name__ == "__main__":
    print("model eps_hat | gamma(90) measured | gamma(60)=gamma(120) measured")
    for m in ("M","T3","T2","T2a"):
        for eh in (0.03,0.1,0.3):
            S = C.setup(m, eh)
            print(f"{m:4s} {eh:4.2f} | {measure(S,90):.3f} | {measure(S,60):.3f}", flush=True)
