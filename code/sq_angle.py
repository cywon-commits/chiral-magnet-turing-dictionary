"""Angle between the two dominant Fourier peaks of a pattern on a rectangular periodic box (sub-bin centroids),
and angular autocorrelation of the ring power (for multi-domain patterns)."""
import numpy as np, pickle, sys
def analyse(u, WX, WY):
    NY, NX = u.shape; v = u - u.mean()
    P = np.abs(np.fft.fft2(v))**2
    kx = np.fft.fftfreq(NX, 1.0/NX)/WX; ky = np.fft.fftfreq(NY, 1.0/NY)/WY      # units of onset k_c
    KX, KY = np.meshgrid(kx, ky); K = np.hypot(KX, KY); ring = (K > 0.7) & (K < 1.3) & (KX >= 0)
    w = P*ring
    def centroid(i, j, h=2):
        ii = (np.arange(i-h, i+h+1)) % NY; jj = (np.arange(j-h, j+h+1)) % NX
        ww = w[np.ix_(ii, jj)]; cx = (ww*KX[np.ix_(ii, jj)]).sum()/ww.sum(); cy = (ww*KY[np.ix_(ii, jj)]).sum()/ww.sum()
        return np.array([cx, cy]), ww.sum()
    i, j = np.unravel_index(np.argmax(w), w.shape); ka, pa = centroid(i, j)
    phi = np.degrees(np.arctan2(KY, KX)); dphi = np.abs(((phi - np.degrees(np.arctan2(ka[1], ka[0])) + 90) % 180) - 90)
    w2 = w*(dphi > 25); i2, j2 = np.unravel_index(np.argmax(w2), w2.shape); kb, pb = centroid(i2, j2)
    ang = np.degrees(np.arccos(abs(ka@kb)/np.linalg.norm(ka)/np.linalg.norm(kb)))
    frac = (pa+pb)/w.sum()
    # angular autocorrelation of ring power (orientation mod 180)
    ph = (np.degrees(np.arctan2(KY, KX)) % 180)[ring]; pw = P[ring]
    hist, _ = np.histogram(ph, bins=180, range=(0, 180), weights=pw)
    hs = np.convolve(np.r_[hist[-6:], hist, hist[:6]], np.exp(-0.5*(np.arange(-6, 7)/2.0)**2), "valid")
    G = np.array([(hs*np.roll(hs, -d)).sum() for d in range(180)]); G /= G[0]
    d = np.arange(20, 91); dpk = d[np.argmax(G[20:91])]
    kurt = (v**4).mean()/(v*v).mean()**2
    return dict(angle=ang, ka=np.linalg.norm(ka), kb=np.linalg.norm(kb), ratio=min(pa, pb)/max(pa, pb), frac=frac, Gpeak=dpk, Gval=G[dpk], G60=G[60], G90=G[90], kurt=kurt)
if __name__ == "__main__":
    for tag in sys.argv[1:]:
        o = pickle.load(open(f"new/{tag}.pkl", "rb"))
        for t, u in o["snaps"][-3:]:
            r = analyse(u.astype(float), o["WX"], o["WY"])
            print(f"{tag} t={t:6.0f} angle={r['angle']:.2f} deg |k|={r['ka']:.3f},{r['kb']:.3f} power ratio={r['ratio']:.2f} two-peak share={r['frac']:.3f} | G peak at {r['Gpeak']} deg (G90={r['G90']:.2f}, G60={r['G60']:.2f}) kurtosis={r['kurt']:.3f}")
