"""Swift-Hohenberg phase scan (uniform / stripes / hexagons) for Fig. 2(b)."""
import numpy as np, pickle
from multiprocessing import Pool
from models import sh_point
def pt(p): return p, sh_point(*p)
if __name__ == "__main__":
    pts = [(r, h) for r in np.round(np.linspace(-1, 0, 13), 4) for h in np.round(np.linspace(0, 0.8, 21), 4)]
    with Pool(2) as pool: res = pool.map(pt, pts, chunksize=4)
    pickle.dump(dict(res), open("scan_sh.pkl", "wb")); print("done")
