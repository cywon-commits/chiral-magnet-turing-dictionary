"""Li–Melcher check: easy-plane anisotropy β tilts helical-mode polarization; gamma(θ;c,s) vs LM Theorem 3."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import brentq
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
def cs2(bk):          # β/κ -> (c², s²), c = out-of-plane weight
    r=4/(bk/2+np.sqrt(bk**2/4+4))**2   # c²/s² with κ=1
    return r/(1+r), 1/(1+r)
def gam(th,bk):
    c2,s2=cs2(bk); c4,s4=c2*c2,s2*s2
    return (0.5+c4+s4*np.cos(th)**2)/((3*(c4+s4)+2*c2*s2)/4)
b0=brentq(lambda b: gam(np.pi/2,b)-1,0.1,10); print("gamma(90)=1 at beta/kappa =",b0," 4/sqrt3 =",4/np.sqrt(3))
print("gamma(120) min over beta:",min(gam(2*np.pi/3,b) for b in np.linspace(0,200,4001)), " at beta=0:",gam(np.pi/2,0),gam(2*np.pi/3,0))
fig,ax=plt.subplots(1,3,figsize=(14,4.1))
bk=np.linspace(0,8,400)
ax[0].plot(bk,[gam(np.pi/2,b) for b in bk],c="#4c78a8",lw=2,label="γ(90°)  (square vs stripe)")
ax[0].plot(bk,[gam(2*np.pi/3,b) for b in bk],c="#e45756",lw=2,label="γ(120°)  (hexagon vs stripe)")
ax[0].axhline(1,c="k",lw=0.7); ax[0].axvline(4/np.sqrt(3),c="k",ls="--",lw=1)
ax[0].text(4/np.sqrt(3)+0.1,1.55,"LM Thm 3(i):\nβ = 4κ/√3",fontsize=8.5)
ax[0].fill_between(bk,0,1,where=bk>b0,color="#4c78a8",alpha=0.12); ax[0].text(5.0,0.8,"square lattice\nbeats stripes",fontsize=8,color="#4c78a8")
ax[0].set_ylim(0.7,1.75); ax[0].set_xlabel("β/κ (easy-plane anisotropy / DMI)"); ax[0].set_ylabel("γ")
ax[0].set_title("(a) cross-coupling vs anisotropy (H = 0)"); ax[0].legend(fontsize=8,frameon=False,loc="upper right")
kk=np.linspace(0,3,100)
ax[1].fill_between(kk,4/np.sqrt(3)*kk,8,color="#4c78a8",alpha=0.25,label="γ(90°) < 1: square vortex–antivortex lattice")
ax[1].fill_between(kk,0,4/np.sqrt(3)*kk,color="#eeeeee",label="γ(90°) > 1: helix")
bb=[brentq(lambda b: gam(np.pi/2,b/k)-1,1e-3,50) for k in kk[1:]]
ax[1].plot(kk[1:],bb,"o",c="k",ms=3,markevery=8,label="our γ(90°) = 1 (numerical)")
ax[1].plot(kk,4/np.sqrt(3)*kk,"k-",lw=1,label="Li–Melcher: β = 4κ/√3")
ax[1].set_xlim(0,3); ax[1].set_ylim(0,6); ax[1].set_xlabel("κ (DMI)"); ax[1].set_ylabel("β")
ax[1].set_title("(b) β–κ plane, H = 0"); ax[1].legend(fontsize=7.5,frameon=True,framealpha=0.9,loc="upper left")
th=np.linspace(5,175,300)
for b,col in [(0,"#999999"),(1,"#9ecae1"),(4/np.sqrt(3),"#4c78a8"),(5,"#08306b")]:
    ax[2].plot(th,gam(np.radians(th),b),c=col,lw=1.8,label=f"β/κ = {b:.2f}")
ax[2].axhline(1,c="k",lw=0.6); [ax[2].axvline(a,c="k",lw=0.4,ls=":") for a in (90,120)]
ax[2].set_xlabel("θ (deg)"); ax[2].set_ylabel("γ(θ)"); ax[2].set_title("(c) γ(θ) as polarization tilts in-plane")
ax[2].legend(fontsize=8,frameon=False,loc="upper center")
fig.tight_layout(); fig.savefig("figS_li_melcher.png",dpi=150); print("ok")
