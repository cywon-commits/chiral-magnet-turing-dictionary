"""Soft-spin magnet with LLB-type dynamics:  dM/dt = -(1/alpha) M x H + H,  H = -δF/δM  (Γ=1 time units).
alpha = Γ/γ (relaxation-to-precession ratio). alpha->inf: model A (used in the 1:1 test)."""
import numpy as np, sys, pickle
from corr11 import Magnet, stripe_growth, hex_amplitude, NX, NY

class MagnetLLB(Magnet):
    def __init__(self, X, H, alpha, dt=0.2):
        self.dt = dt
        super().__init__(X, H); self.alpha = alpha
        Kx, Ky = self.q * np.fft.fftfreq(NX, 1/NX)[None,:]/2*np.ones((NY,1)), self.q*np.sqrt(3)/2*np.fft.fftfreq(NY,1/NY)[:,None]*np.ones((1,NX))
        self.Kx, self.Ky, self.K2 = Kx, Ky, Kx**2 + Ky**2
    def Heff(self, M):
        Mh = np.fft.fft2(M)
        lin = (self.r + self.K2) * Mh
        # 2D i k x M
        cx = 1j * (self.Ky * Mh[2]); cy = 1j * (-self.Kx * Mh[2]); cz = 1j * (self.Kx * Mh[1] - self.Ky * Mh[0])
        lin = lin + 2 * self.D * np.array([cx, cy, cz])
        H = -np.real(np.fft.ifft2(lin)) - self.u * (M**2).sum(0) * M
        H[2] += self.H
        return H
    def step(self, M, nsteps):
        for _ in range(nsteps):
            prec = -np.cross(M, self.Heff(M), axis=0) / self.alpha
            M2 = (M**2).sum(0); Nl = self.u * M2 * M; Nl[2] -= self.H
            rhs = np.fft.fft2(M - self.dt * Nl + self.dt * prec)
            rhs = np.moveaxis(rhs, 0, -1)[..., None]
            M = np.real(np.fft.ifft2(np.moveaxis((self.Minv @ rhs)[..., 0], -1, 0)))
        return M

if __name__ == "__main__":
    H = float(sys.argv[1]); rows = []
    for alpha in (np.inf, 3.0, 1.0, 0.3, 0.1):
        for X in (0.8, 2.6):
            sim = MagnetLLB(X, H, alpha, dt=(0.02 if alpha < 0.5 else 0.1))
            g, A1 = stripe_growth(sim)
            A, _ = hex_amplitude(sim, T_scaled=30) if X == 0.8 else (np.nan, None)
            rows.append((alpha, X, g, A)); print(f"H={H} alpha={alpha} X={X}: sigma_hat={g:.4f}  hexÂ={A}", flush=True)
    pickle.dump(rows, open(f"prec_{H}.pkl", "wb"))
