import pickle, glob, numpy as np, os, sq_angle as A
print("tag        S     eps   F    hT    noise init   T     rms    skew   kurt  angle  Gpk blow")
for fn in sorted(glob.glob("runs/*.pkl")):
    d=pickle.load(open(fn,"rb")); t,u=d["snaps"][-1]; v=u-u.mean(); h=d["hist"]
    try: r=A.analyse(u.astype(float),10,10); ang,gp=r["angle"],r["Gpeak"]
    except Exception: ang,gp=np.nan,-1
    print(f"{os.path.basename(fn)[:-4]:9s} {d['S']:.3f} {d['s']:.2f} {d['F']:.1f} {d['HT']:.2f} {d['NOISE']:.2f} {d['INIT']:6s} {t:6.0f} {v.std():.4f} {(v**3).mean()/(v*v).mean()**1.5:+.3f} {(v**4).mean()/(v*v).mean()**2:.3f} {ang:6.1f} {gp:3d} {d['blow']}")
