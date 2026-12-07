# Leonov units: e=(∇m)^2 + m·curl m + a m^2 + m^4 - h m_z ; linearize about m0 z
import numpy as np, sympy as sp
k2,a,m=sp.symbols('k2 a m',real=True)
# k along x: DMI couples my,mz: m·curl m -> 2*(i k)(... ) ; energy 2x2 block (my,mz):
# quadratic density: k^2|m|^2 + A_perp|my|^2 + A_z|mz|^2 + DMI cross; det of [[k2+Ap, i k],[ -i k, k2+Az]]
Ap=a+2*m**2; Az=a+6*m**2
det=sp.expand((k2+Ap)*(k2+Az)-k2)   # DMI term k·(my mz*) with unit coeff -> off-diagonal i k
print(sp.collect(det,k2))
B=sp.expand(det.coeff(k2,1)); C0=det.coeff(k2,0)
print('Lifshitz (min at k=0 of lowest branch, i.e. B=0 in det quadratic?):')
# lowest eigenvalue lam(k2): minimal over k2; k_c->0 when d lam/dk2 at 0 = 0
lam=((2*k2+Ap+Az)-sp.sqrt((Az-Ap)**2+4*k2))/2
dl=sp.simplify(sp.diff(lam,k2).subs(k2,0)); print('dlam/dk2|0 =',dl,' -> Lifshitz at Az-Ap=4m^2=1 -> m^2=',sp.solve(sp.Eq(4*m**2,1),m))
disc=sp.factor(B**2-4*C0); print('disorder (real/complex k2 roots) B^2-4C=',disc)
print(sp.solve(sp.Eq(disc,0),a))
