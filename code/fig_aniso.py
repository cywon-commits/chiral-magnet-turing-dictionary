import pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import aniso as A
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "mathtext.fontset": "stix", "font.family": "STIXGeneral", "axes.titlelocation": "left"})
RED, BLUE, GREEN, GREY = "#d6404e", "#3a6ea5", "#3f9b4a", "#8c8c8c"
fig = plt.figure(figsize=(7.0, 2.3)); gs = fig.add_gridspec(1, 4, width_ratios=[1.1, 1.2, 1.0, 1.0], wspace=0.62)
a = fig.add_subplot(gs[0]); b_ = np.linspace(0, 3.9, 200)
a.plot(b_, [A.gamma(np.pi/2, x) for x in b_], c=RED, lw=1.5, label=r"$\gamma(90^\circ)$, Eq. (5)"); a.plot(b_, [A.gamma(2*np.pi/3, x) for x in b_], c=BLUE, lw=1.5, ls="--", label=r"$\gamma(120^\circ)$, Eq. (5)")
rows = pickle.load(open("new/aniso_onset.pkl", "rb"))
a.plot([r["beta"] for r in rows], [r[("g90", 0.005)] for r in rows], "o", c=RED, mfc="white", mew=1.1, ms=4.5, label="energy minimization")
a.plot([r["beta"] for r in rows], [r[("g120", 0.005)] for r in rows], "s", c=BLUE, mfc="white", mew=1.1, ms=4)
a.axhline(1, c="k", lw=0.5); a.axvline(2, c=GREY, lw=0.6, ls=":"); a.set_xlabel(r"easy-plane anisotropy $\beta$"); a.set_ylabel(r"$\gamma$"); a.set_ylim(0.6, 1.7)
a.legend(loc="lower left", fontsize=6.8, handlelength=1.5); a.set_title("(a) cross-coupling at onset")
b = fig.add_subplot(gs[1]); d = pickle.load(open("new/aniso_scan.pkl", "rb")); bs = sorted(set(k[0] for k in d)); es = sorted(set(k[1] for k in d))
code = {"para": 0, "stripe": 1, "square": 2, "hex": 3, "fm": 4}
Z = np.array([[code[min(d[(x, e)], key=lambda k: d[(x, e)][k])] for x in bs] for e in es])
b.pcolormesh(bs, np.arange(len(es)), Z, cmap=ListedColormap(["#ececec", "#8fb3d9", "#bfe3c7", "#f0a5a5", "#e3d3a3"]), vmin=-0.5, vmax=4.5, shading="nearest")
b.set_yticks(np.arange(len(es))[::3]); b.set_yticklabels([f"{e:g}" for e in es[::3]]); b.axvline(2, c="k", lw=0.8, ls="--")
rz = [np.interp(A.rc(x), es, np.arange(len(es))) if A.rc(x) <= es[-1] else np.nan for x in bs]; b.plot(bs, rz, "k:", lw=1)
b.text(0.5, 11, "helix", fontsize=8.5); b.text(2.25, 6, "square\nmeron\nlattice", fontsize=8, color="#1e6b40"); b.text(3.0, 12.5, "in-plane\nFM", fontsize=7); b.text(0.75, 16, r"$\beta=2D^2/J$", fontsize=7.5); b.text(0.15, 2.0, r"$r=0$", fontsize=7.5)
b.set_xlabel(r"$\beta$"); b.set_ylabel(r"$\varepsilon=r_c-r$", labelpad=1); b.set_title("(b) ground state, $H=0$")
for j, (tag, ttl) in enumerate([("an_st", r"(c) $\beta=1$"), ("an_sq", r"(d) $\beta=3.2$")]):
    ax = fig.add_subplot(gs[2 + j]); M = pickle.load(open(f"new/{tag}.pkl", "rb"))["snaps"][-1][1]; u = M[2][:120, :120]; v = np.abs(u).max()
    ax.imshow(u, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower", interpolation="bilinear"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl)
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6)
fig.savefig("../figures/fig_aniso.pdf", bbox_inches="tight", pad_inches=0.03)
