import numpy as np
from scipy.ndimage import gaussian_filter
def xi_orient(u, L=10*2*np.pi, sig_wl=0.5):
    """orientational correlation length (in wavelengths) from director psi=exp(2i theta)"""
    N=u.shape[0]; dx=L/N
    gy,gx=np.gradient(u,dx)
    s=sig_wl*2*np.pi/dx
    Jxx=gaussian_filter(gx*gx,s,mode="wrap"); Jyy=gaussian_filter(gy*gy,s,mode="wrap"); Jxy=gaussian_filter(gx*gy,s,mode="wrap")
    psi=(Jxx-Jyy+2j*Jxy); psi=psi/(np.abs(psi)+1e-30)
    P=np.fft.fft2(psi); C=np.real(np.fft.ifft2(np.abs(P)**2))/N**2
    k=np.fft.fftfreq(N)*N; X,Y=np.meshgrid(k,k); R=np.sqrt(X**2+Y**2)*dx/(2*np.pi)
    rb=np.arange(0,N//2)*dx/(2*np.pi); Cr=np.array([C[(R>=a)&(R<a+dx/(2*np.pi))].mean() for a in rb])
    Cr=Cr/Cr[0]; i=np.argmax(Cr<np.exp(-1)); return rb[i] if i>0 else rb[-1]
def corr(a,b): a=a-a.mean(); b=b-b.mean(); return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
def director(u, L=10*2*np.pi, sig_wl=0.5):
    N=u.shape[0]; dx=L/N; gy,gx=np.gradient(u,dx); s=sig_wl*2*np.pi/dx
    Jxx=gaussian_filter(gx*gx,s,mode="wrap"); Jyy=gaussian_filter(gy*gy,s,mode="wrap"); Jxy=gaussian_filter(gx*gy,s,mode="wrap")
    psi=(Jxx-Jyy+2j*Jxy); return psi/(np.abs(psi)+1e-30)
def dcorr(a,b):
    pa,pb=director(a),director(b); return float(np.real(np.mean(pa*np.conj(pb))))
