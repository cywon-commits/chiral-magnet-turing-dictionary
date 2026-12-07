"""Mediator pair (w,z): w_t = Dw lap w + al w - z + s2 u^2 ; z_t = Dz lap z + be w - ga z  (q in units of k_c)
Kernel K(q2) = [-M(q)^{-1}]_ww, M = [[al - Dw q2, -1],[be, -ga - Dz q2]]"""
import numpy as np, itertools
def Kpair(q2,al,be,ga,Dw,Dz):
    m11=al-Dw*q2; m22=-ga-Dz*q2; det=m11*m22+be
    return -m22/det
def stable(al,be,ga,Dw,Dz):
    q2=np.linspace(0,20,2001); m11=al-Dw*q2; m22=-ga-Dz*q2
    return np.all(m11+m22<0) and np.all(m11*m22+be>0), (m11*m22+be).min()
def gam(th,S,K):
    Ns=-3+S*(2*K(0)+K(4)); Nc=-6+S*(2*K(0)+2*K(2*(1-np.cos(th)))+2*K(2*(1+np.cos(th))))
    return Nc/Ns,Ns
phis=np.radians(np.linspace(0.5,89.5,179)); ths=np.radians(np.linspace(1,179,179))
res=[]
for Dw,Dz,ga in itertools.product([0.2,0.5,1],[2,5,10,20],[0.5,1,2]):
  for al in np.linspace(-0.5,1.5,21):
    for be in np.linspace(0.2,6,30):
      ok,mn=stable(al,be,ga,Dw,Dz)
      if not ok or mn<0.02: continue
      K=lambda q2: Kpair(q2,al,be,ga,Dw,Dz)
      kk=[K(q) for q in (0,2,4)]
      if kk[0]+kk[2]>=2*kk[1]: continue
      for S in np.linspace(0.02,3,150)/max(kk):
        g90,Ns=gam(np.pi/2,S,K)
        if Ns>-1.5 or not (0.3<g90<0.8): continue
        gall=np.array([gam(t,S,K)[0] for t in ths])
        if gall.min()<=0: continue
        marg=min(gam(p,S,K)[0]+gam(np.pi/2-p,S,K)[0] for p in phis)-(1+g90)
        g120=gam(2*np.pi/3,S,K)[0]
        res.append((min(marg/(1+g90),(4*g120-1)/3-g90),Dw,Dz,ga,round(al,3),round(be,3),S,Ns,g90,g120,mn))
res.sort(reverse=True); print(len(res))
for r in res[:10]: print(np.round(r,3))
