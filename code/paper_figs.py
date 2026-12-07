"""Publication figures (print size, 9-pt text) for the Turing--chiral-magnet paper.
Run: python3 paper_figs.py [fig numbers]  -> paper/figN.pdf (+png preview)"""
import sys, os, pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch

OUT = os.environ.get("FIGDIR", "../figures"); os.makedirs(OUT, exist_ok=True)
W2 = 7.0      # full page width (in) for figure*
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "lines.linewidth": 1.4, "lines.markersize": 4.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "mathtext.fontset": "stix", "font.family": "STIXGeneral", "savefig.dpi": 300,
    "axes.titlelocation": "left", "axes.titleweight": "normal"})
RED, BLUE, GREEN, ORANGE, GREY, PURPLE = "#d6404e", "#3a6ea5", "#3f9b4a", "#e58a1f", "#8c8c8c", "#7b5ea7"
C_UNI, C_STR, C_HEX = "#ececec", "#8fb3d9", "#f0a5a5"
PH = ListedColormap([C_UNI, C_STR, C_HEX])


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.03); fig.savefig(f"{OUT}/{name}.png", dpi=170, bbox_inches="tight", pad_inches=0.03); plt.close(fig); print("saved", name)


def field_panel(ax, f, title, cmap="RdBu_r"):
    v = np.abs(f).max(); ax.imshow(f, cmap=cmap, vmin=-v, vmax=v, origin="lower", interpolation="bilinear")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6)


# ---------------------------------------------------------------- Fig 1: concept
def fig1():
    fig = plt.figure(figsize=(W2, 2.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[2.35, 0.8, 0.8], height_ratios=[1, 1], wspace=0.1, hspace=0.32)
    ax = fig.add_subplot(gs[:, 0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("(a) dictionary through a shared amplitude equation")
    ax.add_patch(FancyBboxPatch((0.0, 0.02), 0.34, 0.86, boxstyle="round,pad=0.005,rounding_size=0.02", fc="#fbe3e5", ec="none"))
    ax.add_patch(FancyBboxPatch((0.66, 0.02), 0.34, 0.86, boxstyle="round,pad=0.005,rounding_size=0.02", fc="#e2ecf7", ec="none"))
    ax.text(0.17, 0.83, "chiral magnet", ha="center", fontsize=9, weight="bold")
    ax.text(0.83, 0.83, "Turing system", ha="center", fontsize=9, weight="bold")
    rows = [(r"$m_z-m_0$", r"activator $u$"),
            (r"in-plane twist $\mathbf{m}_\perp$", r"inhibitor $v$"),
            (r"$|\mathbf{m}_\perp|^2$", r"mediator $w$"),
            (r"field-induced triad", r"quadratic feed $h_T$"),
            (r"helical $\gamma=\frac{3+\cos^2\theta}{2}$", r"designed $w$ kernel"),
            (r"damping $\alpha\gg m_0$", r"relaxational kinetics")]
    for i, (lft, rgt) in enumerate(rows):
        y = 0.72 - i * 0.125
        ax.text(0.17, y, lft, ha="center", va="center", fontsize=8.5)
        ax.text(0.83, y, rgt, ha="center", va="center", fontsize=8.5)
        if i != 2:
            ax.annotate("", xy=(0.655, y), xytext=(0.345, y), arrowprops=dict(arrowstyle="<->", lw=0.6, color=GREY))
        else:
            for xa, xb in [(0.345, 0.43), (0.655, 0.57)]:
                ax.annotate("", xy=(xb, y), xytext=(xa, y), arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
    ax.text(0.5, 0.93, r"$\dot A_1=\varepsilon A_1+g\bar A_2\bar A_3-|A_1|^2A_1-\gamma(\theta)(|A_2|^2+|A_3|^2)A_1$",
            ha="center", fontsize=8.5)
    ax.text(0.5, 0.465, "invariants\n" r"$X=\varepsilon/g^2$" "\n" r"$\gamma(\theta)$", ha="center", va="center", fontsize=8.5, color="#333")
    M = pickle.load(open("snap_mag_0.5.pkl", "rb")); T = pickle.load(open("snap_tur_0.5.pkl", "rb"))
    c = 64
    field_panel(fig.add_subplot(gs[0, 1]), M["f"][-1][:c, :c], r"(b) magnet $m_z$")
    field_panel(fig.add_subplot(gs[0, 2]), T["f"][-1][:c, :c], r"(c) Turing $u$")
    D0 = pickle.load(open("sq_0.0_0.02_1.pkl", "rb")); D1 = pickle.load(open("sq_0.149_0.02_3.pkl", "rb"))
    field_panel(fig.add_subplot(gs[1, 1]), D0["snaps"][-1][1][:96, :96], "(d) mediator off")
    field_panel(fig.add_subplot(gs[1, 2]), D1["snaps"][-1][1][:96, :96], "(e) mediator on")
    save(fig, "fig1")


# ---------------------------------------------------------------- Fig 2: phase diagrams and asymptotic collapse
def fig2():
    from models import winner, uniform_root
    from reduce import mag_linear, ae_boundaries
    code = {"uni": 0, "stripe": 1, "hex": 2}
    def grid_of(d):
        rs = sorted(set(k[0] for k in d)); Hs = sorted(set(k[1] for k in d))
        Z = np.array([[code.get(winner(d[(r, H)])[0], np.nan) for r in rs] for H in Hs]); return np.array(rs), np.array(Hs), Z
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.55), gridspec_kw=dict(width_ratios=[1.05, 1, 1.05]), constrained_layout=True)
    rs, Hs, Z = grid_of(pickle.load(open("scan2_mag.pkl", "rb"))); dr, dH = rs[1] - rs[0], Hs[1] - Hs[0]
    ax[0].imshow(Z, origin="lower", cmap=PH, vmin=0, vmax=2, aspect="auto", extent=[rs[0] - dr / 2, rs[-1] + dr / 2, Hs[0] - dH / 2, Hs[-1] + dH / 2])
    Mi = np.linspace(1e-3, np.sqrt(2), 400); rl = (Mi ** 4 - 8 * Mi ** 2 + 4) / 4; Hi = Mi * (rl + Mi ** 2)   # linear instability of the polarized state
    ax[0].plot(rl, Hi, "k-", lw=1.1)
    ax[0].text(-2.9, 0.2, "helix", fontsize=8.5); ax[0].text(-2.9, 0.95, "SkX", fontsize=8.5); ax[0].text(-2.9, 2.2, "polarized", fontsize=8.5)
    ax[0].set_xlabel(r"$r$ (reduced temperature)"); ax[0].set_ylabel(r"$H$"); ax[0].set_ylim(0, 3.0)
    ax[0].set_title("(a) chiral magnet")
    rs2, Hs2, Z2 = grid_of(pickle.load(open("scan_sh.pkl", "rb"))); dr2, dH2 = rs2[1] - rs2[0], Hs2[1] - Hs2[0]
    ax[1].imshow(Z2, origin="lower", cmap=PH, vmin=0, vmax=2, aspect="auto", extent=[rs2[0] - dr2 / 2, rs2[-1] + dr2 / 2, Hs2[0] - dH2 / 2, Hs2[-1] + dH2 / 2])
    hh = np.linspace(0, 0.8, 200); ax[1].plot([-3 * uniform_root(1, 1, h) ** 2 for h in hh], hh, "k-", lw=1.1)
    ax[1].text(-0.98, 0.08, "stripes", fontsize=8.5); ax[1].text(-0.98, 0.33, "hexagons", fontsize=8.5); ax[1].text(-0.42, 0.66, "uniform", fontsize=8.5)
    ax[1].set_xlabel(r"$r$"); ax[1].set_ylabel(r"$h$"); ax[1].set_title("(b) scalar Swift–Hohenberg")
    bm = pickle.load(open("bnd_mag_a.pkl", "rb")); bs = pickle.load(open("bnd_sh_a.pkl", "rb"))
    for rows, col, mk, lab in [(bs, BLUE, "s", "Swift–Hohenberg"), (bm, RED, "o", "magnet")]:
        hs = [x for x in rows if x["tag"] == "hs"]
        ax[2].plot([x["epshat"] for x in hs], [x["X"] for x in hs], mk + "-", c=col, label=lab, mfc="white", mew=1.2)
    for g, col in [(2.0, BLUE), (13 / 8, RED)]:
        ax[2].axhline(ae_boundaries(g)[1], c=col, ls="--", lw=1)
    ax[2].text(2.3e-4, 3.72, r"$\gamma=13/8$: $X_{hs}=3.58$", color=RED, fontsize=8)
    ax[2].text(2.3e-4, 1.57, r"$\gamma=2$: $X_{hs}=1.44$", color=BLUE, fontsize=8)
    ax[2].set_xscale("log"); ax[2].set_ylim(0.2, 4.2); ax[2].set_xlabel(r"distance from onset $\hat\varepsilon$")
    ax[2].set_ylabel(r"$X$ at hexagon–stripe boundary"); ax[2].legend(loc="center left", bbox_to_anchor=(0.02, 0.6)); ax[2].set_title("(c) collapse onto normal form")
    save(fig, "fig2")


# ---------------------------------------------------------------- Fig 3: gamma(theta), corresponding states, Li-Melcher
def fig3():
    from reduce import f_hex, f_str
    from scipy.optimize import brentq
    d = pickle.load(open("corr.pkl", "rb"))
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.45), constrained_layout=True)
    th = np.linspace(2, 178, 300); t = np.radians(th)
    ax[0].axhline(2, c=BLUE, ls="--", lw=1.2, label="scalar (SH, symmetric 2-species)")
    ax[0].plot(th, (3 + np.cos(t) ** 2) / 2, c=RED, lw=1.8, label=r"helical: $(3+\cos^2\theta)/2$")
    for a in (60, 90, 120): ax[0].axvline(a, c=GREY, lw=0.5, ls=":")
    ax[0].plot([120], [13 / 8], "o", c=RED); ax[0].text(116, 1.66, "13/8", color=RED, fontsize=8.5, ha="right")
    ax[0].set_xlabel(r"angle $\theta$ between wave vectors (deg)"); ax[0].set_ylabel(r"$\gamma(\theta)$")
    ax[0].set_ylim(1.35, 2.38); ax[0].set_xticks([0, 60, 120, 180]); ax[0].legend(loc="upper center", fontsize=7.8); ax[0].set_title(r"(a) cross-coupling, $H\to0$")
    X = np.linspace(-0.06, 6.2, 400)
    for g, col in [(13 / 8, RED), (2.0, BLUE)]:
        ax[1].plot(X, [f_hex(x, g) - min(0, f_str(x)) for x in X], c=col, lw=1.5)
    ax[1].axhline(0, c="k", lw=0.5)
    for (model, H), mk, fill in [(("mag", 0.03), "o", True), (("sh", 0.01), "s", True), (("mag", 0.08), "o", False), (("sh", 0.04), "s", False)]:
        rows = d[(model, H)]; col = RED if model == "mag" else BLUE
        xs = [r["X"] for r in rows if np.isfinite(r["Fh"])]; ys = [r["Fh"] - (r["Fs"] if np.isfinite(r["Fs"]) else 0) for r in rows if np.isfinite(r["Fh"])]
        ax[1].plot(xs, ys, mk, c=col, mfc=col if fill else "white", mew=1.1, ms=5 if fill else 4,
                   label=("magnet" if model == "mag" else "SH") + f", $H$={H}")
    ax[1].set_xlabel(r"$X=\varepsilon/g^2$"); ax[1].set_ylabel(r"$(E_{\rm hex}-E_{\rm stripe})/E^*$"); ax[1].set_ylim(-0.45, 1.2)
    ax[1].legend(loc="upper left", fontsize=7.5, handletextpad=0.2); ax[1].set_title("(b) corresponding states")
    def cs2(bk):
        rr = 4 / (bk / 2 + np.sqrt(bk ** 2 / 4 + 4)) ** 2; return rr / (1 + rr), 1 / (1 + rr)
    def gam(tt, bk):
        c2, s2 = cs2(bk); return (0.5 + c2 * c2 + s2 * s2 * np.cos(tt) ** 2) / ((3 * (c2 * c2 + s2 * s2) + 2 * c2 * s2) / 4)
    bk = np.linspace(0, 8, 300)
    ax[2].plot(bk, [gam(np.pi / 2, b) for b in bk], c=PURPLE, lw=1.7, label=r"$\gamma(90^\circ)$")
    ax[2].plot(bk, [gam(2 * np.pi / 3, b) for b in bk], c=RED, lw=1.7, label=r"$\gamma(120^\circ)$")
    ax[2].axhline(1, c="k", lw=0.5); ax[2].axvline(4 / np.sqrt(3), c="k", ls="--", lw=0.9)
    ax[2].fill_between(bk, 0, 1, where=bk > 4 / np.sqrt(3), color=PURPLE, alpha=0.12)
    ax[2].text(2.55, 1.3, r"Li–Melcher" "\n" r"$\beta=4\kappa/\sqrt{3}$", fontsize=8)
    ax[2].text(4.6, 0.8, "square vortex\nlattice stable", fontsize=8, color=PURPLE)
    ax[2].set_ylim(0.7, 1.7); ax[2].set_xlabel(r"easy-plane anisotropy $\beta/\kappa$"); ax[2].set_ylabel(r"$\gamma$")
    ax[2].legend(loc="upper right"); ax[2].set_title("(c) tilted polarization")
    save(fig, "fig3")


# ---------------------------------------------------------------- Fig 4: 1:1 correspondence (static + dynamic)
def fig4():
    from turing3 import gamma_formula
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.45), constrained_layout=True)
    X = np.linspace(-0.06, 6.3, 300)
    for g, col, ls, lab in [(13 / 8, "k", "-", r"AE, $\gamma=13/8$"), (2.0, GREY, "--", r"AE, $\gamma=2$")]:
        b = 1 + 2 * g
        ax[0].plot(X, [(1 + np.sqrt(1 + 4 * b * x)) / (2 * b) if 1 + 4 * b * x >= 0 else np.nan for x in X], c=col, ls=ls, lw=1.2, label=lab)
        Xs = np.linspace(0.01, 4.5, 200); ax[1].plot(Xs, (1 - g) * Xs + np.sqrt(Xs), c=col, ls=ls, lw=1.2, label=lab)
    runs = [("magnet", 0.03, RED, "o", True, r"magnet $H$=0.03"), ("magnet", 0.06, RED, "o", False, r"magnet $H$=0.06"),
            ("turing", 0.1, BLUE, "s", True, r"Turing $h_T$=0.1"), ("turing", 0.2, BLUE, "s", False, r"Turing $h_T$=0.2")]
    for which, f, col, mk, fill, lab in runs:
        d = pickle.load(open(f"corr11_{which}_{f}.pkl", "rb")); h = np.array(d["hex"]); s = np.array(d["stripe"])
        kw = dict(c=col, mfc=col if fill else "white", mew=1.1, ms=5 if fill else 4, ls="none")
        ax[0].plot(h[:, 0], h[:, 1], mk, **kw); ax[1].plot(s[:, 0], s[:, 1], mk, label=lab, **kw)
    ax[0].set_xlabel(r"$X$"); ax[0].set_ylabel(r"hexagon amplitude $A/A^*$"); ax[0].legend(fontsize=7.8, loc="lower right")
    ax[0].set_title("(a) stationary SkX / hexagons")
    ax[1].axhline(0, c="k", lw=0.5); ax[1].axvline(1 / (13 / 8 - 1) ** 2, c=GREY, lw=0.6, ls=":")
    ax[1].text(2.66, 0.42, r"$X=(\gamma-1)^{-2}$", fontsize=8); ax[1].set_ylim(-2.9, 0.6)
    ax[1].set_xlabel(r"$X$"); ax[1].set_ylabel(r"stripe$\to$hexagon rate $\hat\sigma$"); ax[1].legend(loc="lower left", fontsize=7.3, handletextpad=0.3, labelspacing=0.25)
    ax[1].set_title("(b) relaxational dynamics")
    th = np.linspace(3, 177, 300); t = np.radians(th)
    ax[2].axhline(2, c=GREY, ls=":", lw=1.3, label="2-species (symmetric)")
    ax[2].plot(th, (3 + np.cos(t) ** 2) / 2, c=RED, lw=1.8, label="magnet")
    ax[2].plot(th, gamma_formula(t), c=BLUE, lw=1.6, ls="--", label="3-species design")
    for a in (60, 120): ax[2].axvline(a, c=GREY, lw=0.5, ls=":")
    ax[2].set_xticks([0, 60, 120, 180]); ax[2].set_ylim(1.18, 2.1); ax[2].set_xlabel(r"$\theta$ (deg)"); ax[2].set_ylabel(r"$\gamma(\theta)$")
    ax[2].legend(loc="lower center", fontsize=7.8, labelspacing=0.25); ax[2].set_title("(c) designed cross-coupling")
    save(fig, "fig4")


# ---------------------------------------------------------------- Fig 5: same-noise snapshots
def fig5():
    from xi import corr, dcorr
    fig = plt.figure(figsize=(W2, 3.7))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.3, 1.35], wspace=0.08, hspace=0.32)
    M5 = pickle.load(open("snap_mag_0.5.pkl", "rb")); T5 = pickle.load(open("snap_tur_0.5.pkl", "rb"))
    fm, ft = M5["f"][-1], T5["f"][-1]; v = np.abs(fm).max()
    field_panel(fig.add_subplot(gs[0, 0]), fm, "(a) magnet, $X$=0.5")
    field_panel(fig.add_subplot(gs[0, 1]), ft, "(b) 3-species")
    a = fig.add_subplot(gs[0, 2]); a.imshow(fm - ft, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower", interpolation="bilinear")
    a.set_xticks([]); a.set_yticks([]); a.set_title("(c) difference")
    for sp in a.spines.values(): sp.set_visible(True); sp.set_linewidth(0.6)
    L = {w: pickle.load(open(f"long_{w}_4.0_8.pkl", "rb")) for w in ("mag", "tur3", "tur2")}
    field_panel(fig.add_subplot(gs[1, 0]), L["mag"]["f"][-1], r"(d) magnet, $X$=4")
    field_panel(fig.add_subplot(gs[1, 1]), L["tur3"]["f"][-1], r"(e) 3-species, $\gamma$=13/8")
    field_panel(fig.add_subplot(gs[1, 2]), L["tur2"]["f"][-1], r"(f) 2-species, $\gamma\approx$2")
    b = fig.add_subplot(gs[0, 4]); c = fig.add_subplot(gs[1, 4])
    T25 = pickle.load(open("new/snap_tur2_0.5.pkl", "rb"))
    b.plot(M5["taus"], [corr(x, y) for x, y in zip(M5["f"], T5["f"])], "o:", c="k", ms=6, mfc="none", mew=1.0, lw=0.8, zorder=5, label="3-sp., $X$=0.5")
    b.plot(M5["taus"], [corr(x, y) for x, y in zip(M5["f"], T25["f"])], "s:", c="k", ms=3, mfc="k", lw=0.8, zorder=6, label="2-sp., $X$=0.5")
    for sd, ls in [(7, "-"), (8, "--")]:
        D = {w: pickle.load(open(f"long_{w}_4.0_{sd}.pkl", "rb")) for w in ("mag", "tur3", "tur2")}
        tt = D["mag"]["taus"]
        b.plot(tt, [corr(x, y) for x, y in zip(D["mag"]["f"], D["tur3"]["f"])], "o" + ls, c=BLUE, ms=3.5, label="3-sp., $X$=4" if sd == 7 else None)
        b.plot(tt, [corr(x, y) for x, y in zip(D["mag"]["f"], D["tur2"]["f"])], "s" + ls, c=ORANGE, ms=3.5, label="2-sp., $X$=4" if sd == 7 else None)
        c.plot(tt, [dcorr(x, y) for x, y in zip(D["mag"]["f"], D["tur3"]["f"])], "o" + ls, c=BLUE, ms=3.5)
        c.plot(tt, [dcorr(x, y) for x, y in zip(D["mag"]["f"], D["tur2"]["f"])], "s" + ls, c=ORANGE, ms=3.5)
    for ax_ in (b, c): ax_.set_xscale("log"); ax_.set_ylim(-0.05, 1.05)
    b.set_ylabel("pattern corr."); b.set_xticklabels([]); b.set_title("(g) correlation with magnet")
    b.legend(loc="lower left", fontsize=6.6, handlelength=1.6, labelspacing=0.2)
    c.set_ylabel("director corr."); c.set_xlabel(r"scaled time $\tau_X=g^2t$"); c.set_title("(h) orientation field")
    save(fig, "fig5")


# ---------------------------------------------------------------- Fig 6: magnet-derived Turing model
def fig7():
    from tmodel import turing_params, lam_T
    from reduce import mag_linear, ae_boundaries
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.5), constrained_layout=True)
    ks = np.linspace(0.3, 1.8, 300)
    for (r, H), ls in [((0.99, 0.03), "-"), ((0.9, 0.1), "--"), ((0.6, 0.25), ":")]:
        P = turing_params(r, H); L = mag_linear(r, H); mp, mz = L["mp"], L["mz"]
        lam_soft = lambda k: k * k + 0.5 * (mz + mp) - np.sqrt((0.5 * (mz - mp)) ** 2 + 4 * k * k)
        ax[0].plot(ks, [lam_T(k, P) for k in ks], c=BLUE, ls=ls, lw=1.5, label=f"$r$={r}, $H$={H}")
        kk = ks[::18]; ax[0].plot(kk, [lam_soft(k) / L["c"] ** 2 for k in kk], "o", c=RED, ms=3.5, mfc="white", mew=1)
    ax[0].axhline(0, c="k", lw=0.5); ax[0].set_ylim(-0.4, 0.9); ax[0].set_xlabel(r"$k$"); ax[0].set_ylabel(r"$\lambda(k)$")
    ax[0].legend(loc="upper center", fontsize=7.5, title="lines: Turing, circles: magnet", title_fontsize=7.5); ax[0].set_title("(a) linear kernels")
    bm = [x for x in pickle.load(open("bnd_mag_a.pkl", "rb")) if x["tag"] == "hs"]; um = pickle.load(open("bnduh_mag.pkl", "rb"))
    tb = pickle.load(open("tbnd.pkl", "rb"))
    ax[1].plot([x["r"] for x in bm], [x["H"] for x in bm], "o", c=RED, ms=6, label="magnet hex–stripe")
    ax[1].plot([x["r"] for x in um], [x["H"] for x in um], "s", c=RED, ms=6, label="magnet uniform–hex")
    ax[1].plot([x["r"] for x in tb if x["tag"] == "hs"], [x["H"] for x in tb if x["tag"] == "hs"], "o", c=BLUE, ms=3, mfc="white", mew=1.1, label="Turing hex–stripe")
    ax[1].plot([x["r"] for x in tb if x["tag"] == "uh"], [x["H"] for x in tb if x["tag"] == "uh"], "s", c=BLUE, ms=3, mfc="white", mew=1.1, label="Turing uniform–hex")
    Hl = np.linspace(0, 0.25, 60); rl = []
    for H in Hl:
        rg = np.linspace(0.5, 1.05, 220); lam = np.array([mag_linear(r, H)["lam"] for r in rg]); idx = np.where(lam < 0)[0]; rl.append(rg[idx.max()] if len(idx) else np.nan)
    ax[1].plot(rl, Hl, "k-", lw=0.9)
    ax[1].set_xlim(0.6, 1.02); ax[1].set_ylim(0, 0.25); ax[1].set_xlabel(r"$r$"); ax[1].set_ylabel(r"$H$")
    ax[1].legend(loc="upper left", fontsize=7.2, handletextpad=0.1); ax[1].set_title("(b) boundaries, magnet units")
    Xuh, Xhs = ae_boundaries(13 / 8)
    ax[2].plot([x["H"] for x in bm], [x["X"] for x in bm], "o-", c=RED, label="magnet")
    ax[2].plot([x["H"] for x in tb if x["tag"] == "hs"], [x["X"] for x in tb if x["tag"] == "hs"], "s--", c=BLUE, mfc="white", mew=1.1, label="derived Turing")
    ax[2].axhline(Xhs, c="k", ls=":", lw=1); ax[2].text(0.1, Xhs + 0.1, r"AE limit $X_{hs}=3.58$", fontsize=8)
    ax[2].set_xlabel(r"$H$"); ax[2].set_ylabel(r"$X$ at hexagon–stripe boundary"); ax[2].set_ylim(0, 4.1)
    ax[2].legend(loc="lower left"); ax[2].set_title("(c) same limit as $H\\to0$")
    save(fig, "fig7")


# ---------------------------------------------------------------- Fig 7: where it ends (Lifshitz, disorder, precession)
def fig8():
    from models import winner
    from reduce import mag_linear, reduce_coeffs
    from scipy.optimize import brentq
    code = {"uni": 0, "stripe": 1, "hex": 2}
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1]), constrained_layout=True)
    d = pickle.load(open("scan2_mag.pkl", "rb")); rs = sorted(set(k[0] for k in d)); Hs = sorted(set(k[1] for k in d))
    Z = np.array([[code.get(winner(d[(r, H)])[0], np.nan) for r in rs] for H in Hs]); dr, dH = rs[1] - rs[0], Hs[1] - Hs[0]
    ax[0].imshow(Z, origin="lower", aspect="auto", cmap=PH, vmin=0, vmax=2, extent=[rs[0] - dr / 2, rs[-1] + dr / 2, Hs[0] - dH / 2, Hs[-1] + dH / 2])
    rr = np.linspace(-3, 1, 400); HL = np.sqrt(2) * (rr + 2)
    ax[0].plot(rr[HL >= 0], HL[HL >= 0], "k--", lw=1.4, label=r"Lifshitz line $k_c\to0$")
    Md = np.linspace(0.02, 2.6, 2000); rd = (Md ** 4 - 8 * Md ** 2 + 4) / 4; Hd = Md * (rd + Md ** 2); ks = np.linspace(0, 4, 801)
    def pst(M, r):
        Ap = r + M ** 2; Az = r + 3 * M ** 2; k2 = ks ** 2; return (((2 * k2 + Ap + Az) - np.sqrt((Az - Ap) ** 2 + 16 * k2)) / 2).min() > 0
    st = np.array([pst(M, r) for M, r in zip(Md, rd)])
    lo = Md < np.sqrt(2)
    ax[0].plot(rd[lo], Hd[lo], "k-", lw=1.1, label="linear instability")
    ax[0].plot(rd[~lo], Hd[~lo], c=ORANGE, lw=1.8, ls="-.", label="disorder line")
    ax[0].text(-0.1, 1.55, "oscillatory\ntails", fontsize=8, color="#a55b00")
    ax[0].annotate("Turing class", xy=(0.85, 0.2), xytext=(0.2, 0.75), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax[0].text(-2.75, 1.05, "SkX by\nnucleation", fontsize=8)
    ax[0].set_xlim(rs[0] - dr / 2, rs[-1] + dr / 2); ax[0].set_ylim(0, 2.9); ax[0].set_xlabel(r"$r$"); ax[0].set_ylabel(r"$H$")
    ax[0].legend(loc="upper left", bbox_to_anchor=(0.1, 1.0), fontsize=7.8); ax[0].set_title("(a) end of the Turing class")
    data = {}
    for H_ in (0.03, 0.06):
        dd = {}
        for (al, X_, g_, A_) in pickle.load(open(f"prec_{H_}.pkl", "rb")):
            dd.setdefault("inf" if np.isinf(al) else al, {})[X_] = g_
        data[H_] = {k_: (v_[0.8], v_[2.6]) for k_, v_ in dd.items()}
    for H, mk in [(0.03, "o"), (0.06, "s")]:
        for j, (X, col) in enumerate([(0.8, BLUE), (2.6, RED)]):
            r = brentq(lambda r: reduce_coeffs(mag_linear(r, H))["X"] - X, 0.3, 1.0); m0 = mag_linear(r, H)["m0"]
            base = data[H]["inf"][j]; pts = np.array([((m0 / a) ** 2, abs(v[j] - base)) for a, v in data[H].items() if a != "inf"])
            ax[1].loglog(pts[:, 0], pts[:, 1], mk, c=col, mfc=col if H == 0.03 else "white", mew=1.1, label=f"$X$={X}, $H$={H}")
    e = np.logspace(-4, -1, 10); ax[1].loglog(e, 0.9 * e, "k:", lw=1, label=r"$\propto\eta^2$")
    ax[1].set_xlabel(r"$\eta^2=(m_0/\alpha)^2$"); ax[1].set_ylabel(r"$|\Delta\hat\sigma|$ vs. relaxational")
    ax[1].legend(loc="upper left", fontsize=7.5); ax[1].set_title("(b) precession correction")
    save(fig, "fig8")


# ---------------------------------------------------------------- Fig 8: square Turing patterns
def fig9():
    from sq_model import params, ae, PAIR
    from sq_pair import Kpair
    from turing3 import gamma_formula
    P = params(); g = lambda x: ae(P, x)[1] / ae(P, x)[0]; g90 = g(np.pi / 2); g120 = g(2 * np.pi / 3); Ns = abs(ae(P, np.pi / 2)[0])
    fig = plt.figure(figsize=(W2, 5.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.02], hspace=0.5)
    top = gs[0].subgridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.42)
    bot = gs[1].subgridspec(1, 4, width_ratios=[1, 1, 1.25, 1], wspace=0.5)
    a = fig.add_subplot(top[0]); th = np.linspace(3, 177, 175); t = np.radians(th)
    a.axhline(2, c=GREY, ls=":", lw=1.3, label="2-species")
    a.plot(th, (3 + np.cos(t) ** 2) / 2, c=RED, lw=1.5, label="magnet")
    a.plot(th, gamma_formula(t), c=BLUE, lw=1.3, ls="--", label="3-species")
    a.plot(th, [g(x) for x in t], c=GREEN, lw=2, label="4-species (squares)")
    a.axhline(1, c="k", lw=0.5); a.set_xticks([0, 60, 90, 120, 180]); a.set_ylim(-0.75, 2.2); a.set_yticks([0, 0.5, 1, 1.5, 2])
    a.set_xlabel(r"$\theta$ (deg)"); a.set_ylabel(r"$\gamma(\theta)$"); a.legend(loc="lower center", fontsize=7.3, ncol=2, columnspacing=0.8, handlelength=1.6); a.set_title(r"(a) $\gamma(90^\circ)=0.305<1$")
    b = fig.add_subplot(top[1]); q = np.linspace(0, 2.4, 300)
    Km = 1 / (1 + q ** 2); Kp = np.array([Kpair(x * x, **{k: PAIR[k] for k in ("al", "be", "ga", "Dw", "Dz")}) for x in q])
    b.plot(q, Km / Km.max(), c=BLUE, ls="--"); b.plot(q, Kp / Kp.max(), c=GREEN, lw=2); b.text(0.05, 0.42, "diffusive", color=BLUE, fontsize=8); b.text(1.72, 0.9, "pair", color=GREEN, fontsize=8)
    for x in (1, np.sqrt(2), 2): b.axvline(x, c=GREY, lw=0.5, ls=":")
    b.set_xticks([0, 1, np.sqrt(2), 2]); b.set_xticklabels(["0", "1", r"$\sqrt{2}$", "2"])
    b.set_xlabel(r"$|Q|/k_c$"); b.set_ylabel("mediator kernel (norm.)"); b.set_title("(b) kernel")
    c = fig.add_subplot(top[2]); ph = np.linspace(1, 89, 120); p = np.radians(ph)
    m = [(g(x) + g(np.pi / 2 - x)) / (1 + g90) - 1 for x in p]
    c.plot(ph, m, c=GREEN, lw=2); c.axhline(0, c="k", lw=0.5); c.fill_between(ph, 0, m, color=GREEN, alpha=0.15)
    c.set_xlabel(r"rhombic angle $\phi$ (deg)"); c.set_ylabel("decay margin"); c.set_ylim(-0.1, 1.7); c.set_xticks([0, 45, 90])
    c.set_title("(c) squares stable")
    def snap(ax, f, title):
        dd = pickle.load(open(f, "rb")); tt, u = dd["snaps"][-1]; field_panel(ax, u[:128, :128], title)
    snap(fig.add_subplot(bot[0]), "sq_0.0_0.02_1.pkl", "(d) mediator off")
    snap(fig.add_subplot(bot[1]), "sq_0.149_0.02_3.pkl", "(e) mediator on")
    e = fig.add_subplot(bot[2]); dd = pickle.load(open("sq_0.149_0.02_4_str.pkl", "rb")); h = np.array(dd["hist"])
    rst = np.sqrt(2) * np.sqrt(0.02 / Ns); rsq = 2 * np.sqrt(0.02 / (Ns * (1 + g90)))
    e.plot(h[:, 0], h[:, 1], c="k", lw=1.4, label="simulation")
    e.axhline(rst, c=BLUE, ls="--", lw=1); e.axhline(rsq, c=GREEN, ls="--", lw=1)
    e.text(1700, rst + 0.002, "AE stripes", color=BLUE, fontsize=8); e.text(1700, rsq - 0.006, "AE squares", color=GREEN, fontsize=8)
    e.set_xlabel(r"$t$"); e.set_ylabel(r"rms $u$"); e.set_ylim(0.105, 0.158); e.set_title("(f) stripes $\\to$ squares")
    snap(fig.add_subplot(bot[3]), "sq_0.149_0.02_7_h10.pkl", r"(g) $g\neq0$, $X$=1.0")
    save(fig, "fig9")
    print("g90", g90, "g120", g120)




# ---------------------------------------------------------------- Fig 9: robustness of square patterns
def fig10():
    from sq_pair import Kpair
    from matplotlib.colors import ListedColormap
    d = pickle.load(open("sq_map.pkl", "rb")); Ss, fs, M = d["Ss"], d["fs"], d["M"]
    q = np.linspace(0.01, 3, 1500)
    qp = np.array([q[np.argmax([Kpair(x * x, 0.7, 5, 2, 0.2 * f, 5 * f) for x in q])] for f in fs])
    code = np.zeros((len(fs), len(Ss)))
    for j, f in enumerate(fs):
        for i, S in enumerate(Ss):
            m = M[(round(S, 4), round(f, 4))]
            if not m["ok"] or 1 + m["g90"] <= 0: c = 3
            elif m["g90"] >= 1: c = 0
            elif m["marg"] <= 0 or m["sqhex"] <= 0: c = 2
            else: c = 1
            code[j, i] = c
    R = lambda f: pickle.load(open(f"runs/{f}.pkl", "rb"))
    fig = plt.figure(figsize=(W2, 5.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 0.78], hspace=0.38)
    top = gs[0].subgridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.42)
    bot = gs[1].subgridspec(1, 6, wspace=0.12)
    a = fig.add_subplot(top[0])
    cm = ListedColormap(["#c9daf0", "#bfe3c7", "#f3d2a8", "#e6e6e6"])
    a.pcolormesh(Ss, qp, code, cmap=cm, vmin=-0.5, vmax=3.5, shading="nearest")
    a.axhline(np.sqrt(2), c="k", lw=0.6, ls=":")
    a.text(0.02, 1.95, "stripes", fontsize=8.5); a.text(0.165, 1.52, "squares", fontsize=8.5, color="#1e6b40")
    a.text(0.29, 1.6, "no cubic\nsaturation", fontsize=8, color="#555"); a.text(0.225, 1.0, "hexagons", fontsize=8, color="#8a5a12")
    sims = [(0.06, 1.0, "stripe"), (0.09, 1.0, "stripe"), (0.12, 1.0, "square"), (0.149, 1.0, "square"), (0.20, 1.0, "square"), (0.24, 1.0, "blow"), (0.28, 1.0, "blow"),
            (0.149, 0.5, "stripe"), (0.149, 0.7, "square"), (0.149, 1.4, "square"), (0.149, 1.8, "hex")]
    mk = {"stripe": ("s", BLUE), "square": ("o", GREEN), "mixed": ("D", GREY), "blow": ("x", "k"), "hex": ("^", ORANGE)}
    for S, f, o in sims:
        y = q[np.argmax([Kpair(x * x, 0.7, 5, 2, 0.2 * f, 5 * f) for x in q])]
        m_, c_ = mk[o]; a.plot(S, y, m_, c=c_, mfc="white" if o != "blow" else c_, mew=1.5, ms=6)
    a.set_xlabel(r"mediator coupling $S=s_1s_2$"); a.set_ylabel(r"kernel peak $|Q|/k_c$"); a.set_xlim(0, 0.4); a.set_ylim(0.96, 2.14)
    a.set_title("(a) where squares are stable")
    b = fig.add_subplot(top[1])
    eps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]; tags = ["eps001", None, "eps005", "eps01", "eps02", "eps04", "eps08"]
    Kn = []
    for e_, t_ in zip(eps, tags):
        if t_ is None: dd = pickle.load(open("sq_0.149_0.02_3.pkl", "rb")); u = dd["snaps"][-1][1]; v = u - u.mean(); Kn.append((v ** 4).mean() / (v * v).mean() ** 2)
        else: Kn.append(R(t_)["hist"][-1, 3])
    Ks = [R(t)["hist"][-1, 3] for t in ("eps02sq", "eps04sq", "eps08sq")]
    b.axhline(2.25, c=GREEN, lw=1, ls="--"); b.axhline(1.5, c=BLUE, lw=1, ls="--"); b.axhline(2.5, c=ORANGE, lw=1, ls="--")
    b.text(0.0105, 2.19, "squares", color=GREEN, fontsize=8); b.text(0.0105, 1.53, "stripes", color=BLUE, fontsize=8); b.text(0.0105, 2.53, "hexagons", color=ORANGE, fontsize=8)
    b.plot(eps, Kn, "o-", c="k", label="from noise"); b.plot([0.2, 0.4, 0.8], Ks, "s", c=GREEN, mfc="white", mew=1.5, ms=6, label="from squares")
    b.set_xscale("log"); b.set_ylim(1.4, 2.8); b.set_xlabel(r"growth rate $\varepsilon$"); b.set_ylabel(r"kurtosis $\langle u^4\rangle/\langle u^2\rangle^2$")
    b.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=7.5); b.set_title("(b) far from onset")
    c = fig.add_subplot(top[2])
    pts = [(26.7, "sq_0.149_0.02_5_h02.pkl"), (4.24, "sq_0.149_0.02_6_h05.pkl"), (2.94, "runs/h006.pkl"), (2.58, "runs/h010e05.pkl"),
           (1.63, "runs/h008.pkl"), (1.09, "runs/h015e05.pkl"), (1.03, "sq_0.149_0.02_7_h10.pkl"), (0.70, "runs/h012.pkl")]
    xs, sk = [], []
    for Xv, f in pts:
        dd = pickle.load(open(f, "rb")); u = dd["snaps"][-1][1]; v = u - u.mean(); xs.append(Xv); sk.append(abs((v ** 3).mean() / (v * v).mean() ** 1.5))
    c.axvline(1.71, c="k", lw=0.8, ls="--")
    c.plot(xs, sk, "o", c="k", ms=5); c.axhline(0.816, c=ORANGE, lw=1, ls="--"); c.axhline(0, c=GREEN, lw=1, ls="--")
    c.text(1.85, 0.92, "energy\ncrossover", fontsize=7.5); c.text(4.5, 0.85, "ideal hexagons", color=ORANGE, fontsize=7.5); c.text(6, 0.03, "ideal squares", color=GREEN, fontsize=7.5)
    c.set_xscale("log"); c.set_ylim(-0.05, 1.05); c.set_xlabel(r"$X=\varepsilon/g^2$"); c.set_ylabel(r"$|$skewness$|$"); c.set_title(r"(c) with quadratic $g\neq0$")
    snaps = [("eps08", "(d) $\\varepsilon$=0.8"), ("eps08sq", "(e) seeded"), ("S009", "(f) $S$=0.09"),
             ("f18", "(g) peak at $k_c$"), ("h008", "(h) $X$=1.6"), ("n010", "(i) $\\sigma$=0.1")]
    for k_, (t_, ttl) in enumerate(snaps):
        dd = R(t_); u = dd["snaps"][-1][1]; field_panel(fig.add_subplot(bot[k_]), u[:112, :112], ttl)
    save(fig, "fig10")


# ---------------------------------------------------------------- Fig 10: persistence and noise
def figS1():
    R = lambda f: pickle.load(open(f"runs/{f}.pkl", "rb"))
    fig, ax = plt.subplots(1, 2, figsize=(W2 * 0.5 + 0.2, 2.2), constrained_layout=True) if False else plt.subplots(1, 2, figsize=(W2, 2.3), constrained_layout=True)
    for t_, col, lab in [("long", "k", "no noise"), ("n001", GREEN, r"$\sigma$=0.01"), ("n003", BLUE, r"$\sigma$=0.03"), ("n010", ORANGE, r"$\sigma$=0.1")]:
        try: h = R(t_)["hist"]
        except Exception: continue
        ax[0].plot(h[:, 0], h[:, 3], c=col, lw=1.2, label=lab); ax[1].plot(h[:, 0], h[:, 1], c=col, lw=1.2, label=lab)
    ax[0].axhline(2.25, c=GREEN, ls=":", lw=1); ax[0].set_ylim(1.4, 2.8); ax[0].set_xlabel(r"$t$"); ax[0].set_ylabel("kurtosis"); ax[0].set_xscale("log")
    ax[0].set_title("(a) squareness over time"); ax[0].legend(loc="lower right", fontsize=7.5)
    ax[1].set_xlabel(r"$t$"); ax[1].set_ylabel(r"rms $u$"); ax[1].set_xscale("log"); ax[1].set_title("(b) amplitude")
    save(fig, "figS1")


# ---------------------------------------------------------------- Fig 10: H=0 coarsening, M vs T3 vs T2
def fig6():
    import glob
    D = {}
    for fn in glob.glob("co/[MT]*_*.pkl"):
        o = pickle.load(open(fn, "rb")); D.setdefault(o["eh"], {}).setdefault(o["seed"], {})[o["model"]] = o
    S = pickle.load(open("co/summary.pkl", "rb"))["H0"]
    rng = np.random.default_rng(1)
    fig = plt.figure(figsize=(W2, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.38, wspace=0.32)
    labs = {"M": "magnet", "T3": r"3-species ($\gamma\simeq$ magnet)", "T2": r"2-species ($\gamma\equiv2$)"}
    cols = {"M": RED, "T3": BLUE, "T2": ORANGE}
    for j, m in enumerate(("M", "T3", "T2")):
        ax = fig.add_subplot(gs[0, j]); u = D[0.3][1][m]["snaps"][640].astype(float)
        field_panel(ax, u, f"({'abc'[j]}) {labs[m]}")
    fig.text(0.5, 0.965, r"$H=0$, $\hat\varepsilon=0.3$, $\tau=640$, same initial noise (20 wavelengths)", ha="center", fontsize=8.5)
    for j, eh in enumerate((0.1, 0.3, 1.0)):
        ax = fig.add_subplot(gs[1, j]); seeds = sorted(s for s in D[eh] if all(m in D[eh][s] for m in ("M", "T3", "T2"))); n = len(seeds)
        taus = np.array(D[eh][seeds[0]]["M"]["taus"])
        for m in ("T2", "T3", "M"):
            rho = np.array([D[eh][s][m]["rho"] for s in seeds])
            l = rho.mean(0) ** -0.5
            bs = np.array([rho[rng.integers(0, n, n)].mean(0) ** -0.5 for _ in range(2000)])
            lo, hi = np.percentile(bs, [16, 84], axis=0)
            ax.fill_between(taus, lo, hi, color=cols[m], alpha=0.18, lw=0)
            ax.plot(taus, l, "o-", c=cols[m], ms=3, lw=1.3, label={"M": "magnet", "T3": "3-species", "T2": "2-species"}[m])
        from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter, NullFormatter
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$\tau=\varepsilon t$")
        ax.xaxis.set_major_locator(FixedLocator([20, 80, 320])); ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        yt = {0.1: [4, 5, 6, 7], 0.3: [2.6, 3.0, 3.4, 3.8], 1.0: [2.2, 2.3, 2.4, 2.5]}[eh]
        ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_locator(NullLocator())
        if j == 0: ax.set_ylabel(r"defect spacing $\ell_d=\langle n_d\rangle^{-1/2}$ (wavelengths)")
        r = S[eh]
        ax.set_title(f"({'def'[j]}) " + r"$\hat\varepsilon=$" + f"{eh}, n={n}")
        R_ = {m: np.array([D[eh][s][m]["rho"] for s in seeds]) for m in ("M", "T3", "T2")}; sl = taus >= 80
        def f_(idx):
            l = {m: -0.5 * np.log(R_[m][idx][:, sl].mean(0)).mean() for m in R_}; return (l["T3"] - l["T2"]) / (l["M"] - l["T2"])
        bb = np.array([f_(rng.integers(0, n, n)) for _ in range(10000)]); bb = bb[np.isfinite(bb)]; lo95, hi95 = np.percentile(bb, [2.5, 97.5])
        ax.text(0.04, 0.96, f"$f={f_(np.arange(n)):.2f}$ ({lo95:.2f}–{hi95:.2f})", transform=ax.transAxes, va="top", fontsize=8)
        if j == 0: ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "fig6")


if __name__ == "__main__":
    which = sys.argv[1:] or [str(i) for i in range(1, 11)]
    for w in which: globals()["fig" + w]()
