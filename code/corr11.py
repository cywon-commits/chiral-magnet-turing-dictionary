"""1:1 correspondence test: 3-species Turing model (gamma=13/8) vs soft-spin chiral magnet (gamma=13/8).
Both evolved on the hex-commensurate cell at their own k_c.
Measured in scaled units: hex amplitude Â(X) and stripe->hex transverse growth rate σ̂(X)=σ/(ε/X).
AE predictions: Â = [1+sqrt(1+4(1+2γ)X)]/[2(1+2γ)],  σ̂_stripe = (1-γ)X + sqrt(X).
"""
import numpy as np, sys, pickle
from turing3 import params, generic_AE, Lk as Lk3, KC as KC_T, kinetics
from reduce import mag_linear, reduce_coeffs
from models import uniform_root

NX, NY = 32, 18
n = np.fft.fftfreq(NX, 1.0 / NX); mm = np.fft.fftfreq(NY, 1.0 / NY)
KAPX = (n / 2.0)[None, :] * np.ones((NY, 1)); KAPY = (np.sqrt(3) / 2.0 * mm)[:, None] * np.ones((1, NX))
KAP2 = KAPX**2 + KAPY**2
Xg = (4 * np.pi * np.arange(NX) / NX)[None, :] * np.ones((NY, 1))
Yg = (4 * np.pi / np.sqrt(3) * np.arange(NY) / NY)[:, None] * np.ones((1, NX))
QV = [np.array([1.0, 0.0]), np.array([-0.5, np.sqrt(3) / 2]), np.array([-0.5, -np.sqrt(3) / 2])]
PEAKS = [(0, 2), (1, -1), (-1, -1)]
NN = NX * NY


def amps(F):
    Fh = np.fft.fft2(F) / NN
    Fh = Fh.reshape(-1, NY, NX)
    return np.array([2 * np.sqrt(np.sum(np.abs(Fh[:, a, b]) ** 2)) for (a, b) in PEAKS])


def theta(j):
    return QV[j][0] * Xg + QV[j][1] * Yg


# ------------------------------- Turing -------------------------------
class Turing:
    def __init__(self, X, hT):
        P0 = params(hT=hT)
        G = generic_AE(P0)
        self.gT, self.Ns, self.e = G["gT"], G["Ns"], G["e"]
        # choose a so that exact growth s at k_c gives X = s|Ns|/gT^2
        from scipy.optimize import brentq
        target = X * self.gT**2 / abs(self.Ns)
        f = lambda a: np.max(np.linalg.eigvals(Lk3(KC_T, params(a=a, hT=hT))).real) - target
        a = brentq(f, P0["a"] - 0.2, P0["a"] + 0.2)
        self.P = params(a=a, hT=hT); self.eps = target; self.X = X
        self.sign = np.sign(self.gT)
        self.tscale = self.gT**2 / abs(self.Ns)          # ε/X
        self.ascale = 2 * abs(self.gT / self.Ns)          # peak amplitude of u per unit Â
        K2 = (KC_T**2) * KAP2
        self.den = [1 + self.dt * dd * K2 for dd in (1.0, self.P["d"], self.P["dw"])]

    dt = 0.1

    def field(self, A):
        U = np.zeros((3, NY, NX))
        for j in range(3):
            U += np.outer(self.e, 2 * A[j] * np.cos(theta(j)).ravel()).reshape(3, NY, NX)
        return U

    def step(self, U, nsteps):
        for _ in range(nsteps):
            R = kinetics(U, self.P)
            U = np.array([np.real(np.fft.ifft2(np.fft.fft2(U[i] + self.dt * R[i]) / self.den[i])) for i in range(3)])
        return U

    def amp(self, U):
        return amps(U[0])  # e_u = 1


# ------------------------------- Magnet (model-A relaxational) -------------------------------
class Magnet:
    dt = 0.2

    def __init__(self, X, H, D=1.0, u=1.0):
        from scipy.optimize import brentq
        f = lambda r: reduce_coeffs(mag_linear(r, H, D, u))["X"] - X
        r = brentq(f, 0.5, 1.0)
        L = mag_linear(r, H, D, u); R = reduce_coeffs(L)
        self.r, self.H, self.D, self.u, self.L, self.R = r, H, D, u, L, R
        self.X = X; self.eps = -L["lam"]
        self.sign = -1.0   # favourable triad phase for m0>0
        self.tscale = R["k3"] ** 2 / (2 * R["qs"])
        self.ascale = R["k3"] / (4 * R["qs"])
        self.q = L["kc"]
        Kx, Ky = self.q * KAPX, self.q * KAPY; K2 = Kx**2 + Ky**2
        # implicit linear operator per k: (r+K2) I + 2D i [k]x
        Mop = np.zeros((NY, NX, 3, 3), complex)
        for i in range(3): Mop[..., i, i] = 1 + self.dt * (r + K2)
        kx3 = np.zeros((NY, NX, 3)); kx3[..., 0] = Kx; kx3[..., 1] = Ky
        cross = np.zeros((NY, NX, 3, 3))
        cross[..., 0, 1], cross[..., 0, 2] = -0.0, Ky
        cross[..., 1, 0], cross[..., 1, 2] = 0.0, -Kx
        cross[..., 2, 0], cross[..., 2, 1] = -Ky, Kx
        # (curl M)^ = i k x M^ ; k x M = [ky Mz - 0, 0 - kx Mz, kx My - ky Mx]
        Mop += self.dt * 2 * D * 1j * cross
        self.Minv = np.linalg.inv(Mop)
        self.m0 = uniform_root(r, u, H)

    def field(self, A):
        c, s = self.L["c"], self.L["s"]
        M = np.zeros((3, NY, NX)); M[2] += self.m0
        for j in range(3):
            th = theta(j); zq = np.array([-QV[j][1], QV[j][0]])
            a = 2 * A[j]
            M[2] += a * c * np.cos(th); M[0] += -a * s * zq[0] * np.sin(th); M[1] += -a * s * zq[1] * np.sin(th)
        return M

    def step(self, M, nsteps):
        for _ in range(nsteps):
            M2 = (M**2).sum(0)
            Nl = self.u * M2 * M; Nl[2] -= self.H
            rhs = np.fft.fft2(M - self.dt * Nl)                      # (3,NY,NX)
            rhs = np.moveaxis(rhs, 0, -1)[..., None]                  # (NY,NX,3,1)
            M = np.real(np.fft.ifft2(np.moveaxis((self.Minv @ rhs)[..., 0], -1, 0)))
        return M

    def amp(self, M):
        Mt = M.copy(); Mt[2] -= Mt[2].mean()
        return amps(Mt)


def hex_amplitude(sim, gam=13 / 8, T_scaled=60.0):
    b = 1 + 2 * gam
    Ah = (1 + np.sqrt(max(0, 1 + 4 * b * sim.X))) / (2 * b)
    A0 = sim.sign * 1.1 * Ah * sim.ascale / 2
    F = sim.field([A0, A0, A0])
    nst = int(T_scaled / (sim.tscale * sim.dt)); chunk = max(1, nst // 20)
    hist = []
    for i in range(20):
        F = sim.step(F, chunk); hist.append(sim.amp(F).mean() / sim.ascale)
    return hist[-1], hist


def stripe_growth(sim, T_scaled=3.0, delta=0.02):
    A1 = sim.sign * np.sqrt(max(sim.X, 1e-6)) * sim.ascale / 2
    F = sim.field([A1, 0, 0])
    F = sim.step(F, int(20.0 / (sim.tscale * sim.dt)))       # relax stripe (scaled time 20)
    base = sim.amp(F)
    F = F + (sim.field([0, delta * A1, delta * A1]) - sim.field([0, 0, 0]))
    nst = int(T_scaled / (sim.tscale * sim.dt)); k = 10; ch = max(1, nst // k)
    ts, a23 = [], []
    for i in range(k + 1):
        am = sim.amp(F); ts.append(i * ch * sim.dt * sim.tscale); a23.append(0.5 * (am[1] + am[2]))
        F = sim.step(F, ch)
    ts, a23 = np.array(ts), np.array(a23)
    return np.polyfit(ts[2:], np.log(a23[2:]), 1)[0], base[0] / sim.ascale


if __name__ == "__main__":
    which = sys.argv[1]; fld = float(sys.argv[2])
    Xs_hex = [-0.04, 0.0, 0.5, 1.5, 3.0, 6.0]
    Xs_str = [0.8, 1.5, 2.2, 2.6, 3.0, 4.0]
    out = dict(hex=[], stripe=[])
    for X in Xs_hex:
        sim = Turing(X, fld) if which == "turing" else Magnet(X, fld)
        A, h = hex_amplitude(sim)
        out["hex"].append((X, A, h[-2])); print(which, fld, "hex X=%.2f Â=%.4f (prev %.4f)" % (X, A, h[-2]), flush=True)
    for X in Xs_str:
        sim = Turing(X, fld) if which == "turing" else Magnet(X, fld)
        g, A1 = stripe_growth(sim)
        out["stripe"].append((X, g, A1)); print(which, fld, "stripe X=%.2f σ̂=%.4f  Â_stripe=%.4f (AE √X=%.4f)" % (X, g, A1, np.sqrt(X)), flush=True)
    pickle.dump(out, open(f"corr11_{which}_{fld}.pkl", "wb"))
