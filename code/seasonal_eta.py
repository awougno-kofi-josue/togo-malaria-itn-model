"""Seasonal effective coverage eta(t) = eta_bar + A cos(2 pi (t - t_peak)/T) in Model A (model equations unchanged).
Floquet criterion: DFE globally attractive if rho(Phi(T)) < 1, Phi' = J0(t) Phi, Phi(0)=I."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from malaria_simulations import PAR, ab, rhsA, R_A, eta_c, OUT
P=PAR; T=365.0; LOG=[]
def say(s=""): print(s); LOG.append(s)
ec=eta_c(R_A)
def eta_t(t,eb,A,tp=0.0): return eb+A*np.cos(2*np.pi*(t-tp)/T)
def J0(t,eb,A,tp=0.0):
    a,mu=ab(eta_t(t,eb,A,tp)); return np.array([[-P["g"],P["m"]*a*P["b"]],[a*P["c"],-mu]])
def monodromy(eb,A,tp=0.0):
    f=lambda t,v:(J0(t,eb,A,tp)@v.reshape(2,2)).ravel()
    s=solve_ivp(f,(0,T),np.eye(2).ravel(),rtol=1e-11,atol=1e-13); return s.y[:,-1].reshape(2,2)
def mult(eb,A,tp=0.0): return max(abs(np.linalg.eigvals(monodromy(eb,A,tp))))
def expo(eb,A,tp=0.0): return np.log(mult(eb,A,tp))/T          # Floquet exponent (1/day)
def main():
    say(f"eta_c (constant coverage) = {ec:.6f}")
    say("\n== Phase independence of the Floquet multiplier ==")
    for tp in (0,90,200): say(f"eta_bar=0.55, A=0.3, t_peak={tp}: multiplier={mult(0.55,0.3,tp):.8f}")
    say("\n== Mean-coverage threshold eta_bar_c(A): Floquet multiplier = 1 ==")
    thr={}
    for A in (0.0,0.1,0.2,0.3,0.4):
        thr[A]=brentq(lambda e:mult(e,A)-1,max(A,0.05),1-A,xtol=1e-9)
        say(f"A={A}: eta_bar_c={thr[A]:.4f}; trough criterion would need eta_bar >= eta_c + A = {ec+A:.4f}")
    say("\n== Nonlinear check, eta_bar between thr(0.2) and thr(0.4) ==")
    eb=round(0.5*(thr[0.2]+thr[0.4]),3); say(f"chosen eta_bar={eb}"); u0=np.array([.3,.15]); tt=np.linspace(0,10*T,3000)
    fig,ax=plt.subplots(1,3,figsize=(16,6))
    for A,c in ((0.2,"C0"),(0.4,"C3")):
        m=mult(eb,A); f=lambda t,z:rhsA(z,eta_t(t,eb,A))
        s=solve_ivp(f,(0,10*T),u0,method="RK45",rtol=1e-9,atol=1e-13,dense_output=True,max_step=2); x=s.sol(tt)[0]
        fl=lambda t,v:(J0(t,eb,A)@v.reshape(2,2)).ravel(); sb=solve_ivp(fl,(0,10*T),np.eye(2).ravel(),rtol=1e-10,atol=1e-13,dense_output=True)
        bd=np.array([(sb.sol(t).reshape(2,2)@u0)[0] for t in tt])
        say(f"A={A}: trough={eb-A:.2f}, R(eta(t))>1 for {np.mean([R_A(eta_t(t,eb,A))>1 for t in tt]):.2f} of the time; multiplier={m:.4f}; x(10y)={x[-1]:.3e}; max x last year={x[tt>9*T].max():.3e}; max(x-bound)={np.max(x-bd):.1e}")
        ax[0].plot(tt/T,eta_t(tt,eb,A),c,label=f"$A={A}$"); 
        ax[1].semilogy(tt/T,np.maximum(x,1e-14),c); 
        ax[2].semilogy(tt/T,np.maximum(bd,1e-14),c,ls="--")
    ax[0].axhline(ec,color="k",ls=":",label="$\\eta_c$");
    ax[0].set_xlim(0,3); ax[0].legend(fontsize=7); 
    print("\n")
    ax[0].set_ylabel("effective coverage $\\eta(t)$")

    ax[1].set_ylabel("$x(t)$ (nonlinear model)"); 
    ax[2].set_ylabel("Floquet bound $(\\Phi(t)u_0)_1$"); 
    print("\n")
    ax[1].set_ylim(1e-14,1); ax[2].set_ylim(1e-14,1e4)
    for a_ in ax: a_.set_xlabel("years"); a_.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT/"seasonal.png",dpi=250); plt.close(fig)
    (OUT.parent/"results_seasonal.txt").write_text("\n".join(LOG)+"\n")
if __name__=="__main__": main()
