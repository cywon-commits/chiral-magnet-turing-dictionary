"""Uniform-hex boundary by bisection on predicate 'relaxed hex exists and has lower energy than uniform'."""
import sys, pickle, numpy as np
from boundary import e_state, lin
from reduce import reduce_coeffs, ae_boundaries

model = sys.argv[1]
Hs = [float(x) for x in sys.argv[2].split(",")]
rows = []
for H in Hs:
    L0 = lin(model, 1.0 if model == "mag" else 0.0, H)
    # bracket: hex wins at r_in (inside), uniform wins at r_out
    r_out = (1.0 + 0.02) if model == "mag" else 0.02
    r_in = None
    for dr in np.linspace(0.0, 40 * H * H + 0.05, 30)[1:]:
        rr = r_out - dr
        if e_state(model, rr, H, "hex") < e_state(model, rr, H, "uni") - 1e-13:
            r_in = rr; break
    if r_in is None:
        print(model, H, "no hex found"); continue
    a, b = r_in, r_out
    for _ in range(30):
        mid = 0.5 * (a + b)
        if e_state(model, mid, H, "hex") < e_state(model, mid, H, "uni") - 1e-13: a = mid
        else: b = mid
    rc = 0.5 * (a + b)
    R = reduce_coeffs(lin(model, rc, H)); Xuh, Xhs = ae_boundaries(R["gamma"])
    rows.append(dict(model=model, H=H, tag="uh", r=rc, **R, Xuh=Xuh, Xhs=Xhs))
    print(model, H, "uh", f"r={rc:.7f} X={R['X']:.4f} gamma={R['gamma']:.3f} AE Xuh={Xuh:.4f} epshat={R['epshat']:.5f}", flush=True)
pickle.dump(rows, open(f"bnduh_{model}.pkl", "wb"))
