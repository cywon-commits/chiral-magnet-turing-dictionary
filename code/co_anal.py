"""f = log[L(T3)/L(T2)] / log[L(M)/L(T2)], paired bootstrap over seeds (68% interval).
Two lengths: (i) director correlation length xi (1/e), used only for tau where no sample has reached the
box limit (xi > L/2 = 10 wavelengths); (ii) defect spacing l_d = <rho>^(-1/2) from the sample-mean density
of +/-1/2 disclinations, which stays defined until defects vanish."""
import glob, pickle, numpy as np
rng = np.random.default_rng(0)
MODELS = ("M", "T3", "T2")

def collect(pattern, key):
    D = {}
    for fn in glob.glob(pattern):
        o = pickle.load(open(fn, "rb")); D.setdefault(o[key], {}).setdefault(o["seed"], {})[o["model"]] = o
    return D

def boot(fun, n, B=4000):
    v = np.array([fun(rng.integers(0, n, n)) for _ in range(B)]); v = v[np.isfinite(v)]
    return np.percentile(v, [16, 84]) if len(v) > B // 2 else (np.nan, np.nan)

def analyse(D, label, tmin=80):
    out = {}
    for k in sorted(D):
        seeds = sorted(s for s in D[k] if all(m in D[k][s] for m in MODELS))
        if len(seeds) < 2: continue
        n = len(seeds); taus = np.array(D[k][seeds[0]]["M"]["taus"])
        xi = {m: np.array([D[k][s][m]["xi"] for s in seeds], float) for m in MODELS}
        rho = {m: np.array([D[k][s][m]["rho"] for s in seeds], float) for m in MODELS}
        ok = np.all([np.isfinite(xi[m]).all(0) for m in MODELS], 0)          # tau with no censored sample
        sx = (taus >= tmin) & ok
        def f_xi(idx, sl=sx):
            if not sl.any(): return np.nan
            l = {m: np.log(xi[m][idx][:, sl]).mean() for m in MODELS}
            return (l["T3"] - l["T2"]) / (l["M"] - l["T2"])
        sr = (taus >= tmin) & np.all([rho[m].mean(0) > 0 for m in MODELS], 0)
        def f_rho(idx, sl=sr):
            if not sl.any(): return np.nan
            l = {m: -0.5 * np.log(rho[m][idx][:, sl].mean(0)).mean() for m in MODELS}
            return (l["T3"] - l["T2"]) / (l["M"] - l["T2"])
        allidx = np.arange(n)
        r = dict(n=n, taus=taus, ok=ok,
                 fxi=f_xi(allidx), fxi_ci=boot(f_xi, n), fxi_range=(taus[sx].min(), taus[sx].max()) if sx.any() else None,
                 frho=f_rho(allidx), frho_ci=boot(f_rho, n),
                 fxi_t=[f_xi(allidx, taus == t) if ok[i] else np.nan for i, t in enumerate(taus)],
                 frho_t=[f_rho(allidx, taus == t) for t in taus],
                 xi_med={m: np.nanmedian(np.where(np.isfinite(xi[m]), xi[m], 10.0), 0) for m in MODELS},
                 rho={m: rho[m].mean(0) for m in MODELS}, rho_se={m: rho[m].std(0) / np.sqrt(n) for m in MODELS},
                 cens={m: (~np.isfinite(xi[m])).mean(0) for m in MODELS})
        lm = lambda m: -0.5 * np.log(rho[m][:, sr].mean(0)).mean()
        r["speed_M_T2"] = np.exp(lm("M") - lm("T2")); r["speed_T3_T2"] = np.exp(lm("T3") - lm("T2"))
        out[k] = r
        print(f"{label}={k}  n={n}")
        print(f"  defect spacing (tau>={tmin}): l(M)/l(T2)={r['speed_M_T2']:.3f}  l(T3)/l(T2)={r['speed_T3_T2']:.3f}"
              f"  f_rho={r['frho']:.2f} [{r['frho_ci'][0]:.2f},{r['frho_ci'][1]:.2f}]")
        print(f"  xi (uncensored tau {r['fxi_range']}): f_xi={r['fxi']:.2f} [{r['fxi_ci'][0]:.2f},{r['fxi_ci'][1]:.2f}]")
        print("  f_rho(tau):", " ".join(f"{t}:{x:.2f}" for t, x in zip(taus, r["frho_t"])))
        print("  rho M/T3/T2 at", taus[-1], ":", " / ".join(f"{r['rho'][m][-1]:.4f}" for m in MODELS),
              "| censored xi fraction at end:", " / ".join(f"{r['cens'][m][-1]:.1f}" for m in MODELS))
    return out

if __name__ == "__main__":
    R = dict(H0=analyse(collect("co/[MT]*_*.pkl", "eh"), "eps_hat"),
             X=analyse(collect("co/X_*.pkl", "X"), "X"))
    pickle.dump(R, open("co/summary.pkl", "wb"))
