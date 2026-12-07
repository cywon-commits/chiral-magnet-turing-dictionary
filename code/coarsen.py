"""Direct coarsening comparison at H=0 (h_T=0): magnet M, 3-species Turing T3 (gamma(120)=13/8), 2-species T2 (gamma=2).
Same scaled noise (units of k_c and stripe amplitude A*), same eps_hat = eps/(xi0^2 k_c^2), time tau = eps*t.
ETD1 time stepping: exact per-k propagation of the full linear 3x3 operator, nonlinear terms explicit (d tau = 0.05).
usage: python coarsen.py MODEL EPSHAT SEED   (MODEL in M,T3,T2)
"""
import sys, time, pickle, numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.ndimage import gaussian_filter
import turing3 as T

NW, NG = 20, 256
Q2B, PVB = 0.5842, 1.3344   # same structure, retuned so that the measured gamma(120) equals the magnet's at eps_hat=0.1
Q2A, PVA = 1.0848826711, 2.4779589169   # u_t += Q2A*u*v, v_t += PVA*u^2: g=0 and gamma(120 deg)=13/8 at onset
TAUS = [20, 28, 40, 57, 80, 113, 160, 226, 320, 453, 640]
DTAU = float(__import__("os").environ.get("DTAU","0.05"))

# ---------------- linear operators ----------------
def L_mag(kx, ky, r, D=1.0):
    k2 = kx**2 + ky**2
    L = np.zeros(kx.shape + (3, 3), complex)
    for i in range(3): L[..., i, i] = -(r + k2)
    cr = np.zeros(kx.shape + (3, 3)); cr[..., 0, 2] = ky; cr[..., 1, 2] = -kx; cr[..., 2, 0] = -ky; cr[..., 2, 1] = kx
    return L - 2 * D * 1j * cr

def L_tur(kx, ky, a):
    k2 = kx**2 + ky**2
    L = np.zeros(kx.shape + (3, 3), complex)
    L[..., 0, 0] = a - k2; L[..., 0, 1] = -1; L[..., 1, 0] = T.B; L[..., 1, 1] = -T.C - T.D * k2
    L[..., 2, 2] = -T.RHO - T.DW * k2
    return L

def sigma_tur(k, a):
    return np.max(np.linalg.eigvals(L_tur(np.array(k), np.array(0.0), a)).real)

def tur_eps_hat(a):
    kc = minimize_scalar(lambda k: -sigma_tur(k, a), bounds=(0.2, 1.2), method="bounded").x
    e = sigma_tur(kc, a); h = 1e-3
    spp = (sigma_tur(kc + h, a) - 2 * e + sigma_tur(kc - h, a)) / h**2
    return e / (-0.5 * spp * kc**2), e

def setup(model, eh):
    if model == "M":
        r = 1.0 - eh; kc = 1.0; eps = eh
        Lf = lambda kx, ky: L_mag(kx, ky, r)
        def NL(F):
            m2 = (F**2).sum(0); return -m2 * F
        obs = 2
    else:
        a = brentq(lambda a: tur_eps_hat(a)[0] - eh, T.AC + 1e-6, T.AC + 3.0)
        eps = tur_eps_hat(a)[1]; kc = T.KC
        s1 = 0.0 if model in ("T2", "T2a", "T2b") else T.S1
        qa, pva = (Q2A, PVA) if model == "T2a" else ((Q2B, PVB) if model == "T2b" else (0.0, 0.0))   # two-species resonant control: gamma(120)=13/8, gamma=2 elsewhere
        Lf = lambda kx, ky: L_tur(kx, ky, a)
        def NL(F):
            u, v, w = F; return np.array([qa * u * v + s1 * u * w - u**3, pva * u**2, T.S2 * u**2])
        obs = 0
    return dict(Lf=Lf, NL=NL, obs=obs, eps=eps, kc=kc)

def propagators(S, nx, ny, Lx, Ly, dt):
    kx = 2 * np.pi * np.fft.rfftfreq(nx, Lx / nx); ky = 2 * np.pi * np.fft.fftfreq(ny, Ly / ny)
    KX, KY = np.meshgrid(kx, ky)
    L = S["Lf"](KX, KY)
    lam, V = np.linalg.eig(L); Vi = np.linalg.inv(V)
    z = lam * dt
    phi = np.where(np.abs(z) < 1e-8, dt * (1 + z / 2), np.expm1(z) / np.where(lam == 0, 1, lam))
    E = V @ (np.exp(z)[..., None] * Vi); P = V @ (phi[..., None] * Vi)
    top = np.argmax(lam.real, -1)
    vtop = np.take_along_axis(V, top[..., None, None].repeat(3, -2), -1)[..., 0]
    return E, P, vtop, KX, KY

def stepper(S, E, P, shape):
    def step(Fh):
        F = np.fft.irfft2(Fh, s=shape, axes=(-2, -1))
        Nh = np.fft.rfft2(S["NL"](F), axes=(-2, -1))
        Fh = np.fft.rfft2(F, axes=(-2, -1))   # re-project onto real fields (kills round-off growth of the non-Hermitian part)
        Fh = np.einsum("...ij,j...->i...", E, Fh) + np.einsum("...ij,j...->i...", P, Nh)
        return Fh
    return step

def init_from(dh, vtop, obs, amp):
    """noise spectrum dh (observed component) projected on the growing eigenvector"""
    ratio = vtop / np.where(np.abs(vtop[..., obs:obs + 1]) > 1e-12, vtop[..., obs:obs + 1], 1)
    return np.moveaxis(ratio, -1, 0) * (amp * dh)[None]

def astar(S, model):
    """saturated stripe amplitude of the observed component (single wavelength box)"""
    n = 16; Lx = 2 * np.pi / S["kc"]; dt = DTAU / S["eps"]
    E, P, vtop, KX, KY = propagators(S, n, n, Lx, Lx, dt)
    dh = np.zeros(KX.shape, complex); dh[0, 1] = n * n * 0.01
    Fh = init_from(dh, vtop, S["obs"], 1.0)
    st = stepper(S, E, P, (n, n))
    for _ in range(int(60 / DTAU)): Fh = st(Fh)
    F = np.fft.irfft2(Fh, s=(n, n), axes=(-2, -1))
    return np.abs(F[S["obs"]]).max()

def noise_hat(seed, kxs, kys, kc):
    rng = np.random.default_rng(seed)
    z = np.fft.rfft2(rng.standard_normal((NG, NG)))
    K = np.sqrt(kxs**2 + kys**2) / kc
    z *= np.exp(-((K - 1) / 0.25) ** 2)
    d = np.fft.irfft2(z, s=(NG, NG)); return z / d.std()

# ---------------- measurements (box in wavelengths) ----------------
def director(u, sig_wl=0.5):
    dx = NW / NG  # in wavelengths
    gy, gx = np.gradient(u, dx); s = sig_wl / dx
    Jxx = gaussian_filter(gx * gx, s, mode="wrap"); Jyy = gaussian_filter(gy * gy, s, mode="wrap"); Jxy = gaussian_filter(gx * gy, s, mode="wrap")
    psi = Jxx - Jyy + 2j * Jxy; return psi / (np.abs(psi) + 1e-30)

def xi_len(psi):
    N = psi.shape[0]; dx = NW / N
    P = np.fft.fft2(psi); C = np.real(np.fft.ifft2(np.abs(P) ** 2)) / N**2
    k = np.fft.fftfreq(N) * N; X, Y = np.meshgrid(k, k); R = np.sqrt(X**2 + Y**2) * dx
    rb = np.arange(0, N // 2) * dx
    Cr = np.array([C[(R >= a - dx / 2) & (R < a + dx / 2)].mean() for a in rb]); Cr /= Cr[0]
    i = np.argmax(Cr < np.exp(-1))
    if i == 0: return np.nan, Cr
    x = rb[i - 1] + (rb[i] - rb[i - 1]) * (Cr[i - 1] - np.exp(-1)) / (Cr[i - 1] - Cr[i])
    return x, Cr

def defects(psi, sub=2):
    p = np.angle(psi[::sub, ::sub])
    w = lambda a, b: np.angle(np.exp(1j * (b - a)))
    p1, p2, p3 = np.roll(p, -1, 1), np.roll(np.roll(p, -1, 1), -1, 0), np.roll(p, -1, 0)
    W = (w(p, p1) + w(p1, p2) + w(p2, p3) + w(p3, p)) / (2 * np.pi)
    return np.abs(np.round(W)).sum() / NW**2   # +/-1/2 disclinations per wavelength^2

def run(model, eh, seed):
    S = setup(model, eh); As = astar(S, model)
    Lb = NW * 2 * np.pi / S["kc"]; dt = DTAU / S["eps"]
    E, P, vtop, KX, KY = propagators(S, NG, NG, Lb, Lb, dt)
    dh = noise_hat(seed, KX, KY, S["kc"])
    Fh = init_from(dh, vtop, S["obs"], 0.05 * As)
    st = stepper(S, E, P, (NG, NG))
    out = dict(model=model, eh=eh, seed=seed, eps=S["eps"], Astar=As, taus=TAUS, xi=[], rho=[], snaps={})
    tau = 0.0
    for tt in TAUS:
        n = int(round((tt - tau) / DTAU))
        for _ in range(n): Fh = st(Fh)
        tau += n * DTAU
        u = np.fft.irfft2(Fh[S["obs"]], s=(NG, NG)) / As
        psi = director(u); x, _ = xi_len(psi)
        out["xi"].append(x); out["rho"].append(defects(psi))
        if tt in (80, 640): out["snaps"][tt] = u.astype(np.float16)
    return out

if __name__ == "__main__":
    model, eh, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    t0 = time.time(); o = run(model, eh, seed); o["wall"] = time.time() - t0
    pickle.dump(o, open(f"co/{model}_{eh}_{seed}.pkl", "wb"))
    print(model, eh, seed, f"{o['wall']:.0f}s", " ".join(f"{x:.2f}" for x in o["xi"]))
