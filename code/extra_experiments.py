"""Additional verification: analytic sensitivities, explicit decay rate, nonlinear net response,
waning-coverage campaigns, and exact scaling (non-identifiability) symmetries. Illustrative parameters."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.linalg import expm
from malaria_simulations import PAR, ab, rhsA, R_A, eta_c, OUT
LOG=[]
def say(s=""): print(s); LOG.append(s)
ec = eta_c(R_A); P = PAR

# E1 analytic sensitivities of eta_c (implicit differentiation) vs finite differences
a, mu = ab(ec); D = 2*P["p"]/a + P["q"]/mu
logR_th = {"m":1/P["m"],"b":1/P["b"],"c":1/P["c"],"g":-1/P["g"],"a0":2/a,"mu0":-1/mu,"p":-2*ec/a,"q":-ec/mu}
say(f"== E1: eta_c={ec:.6f}, D=2p/a+q/mu at eta_c = {D:.5f}")
say("param  d(eta_c)/d(theta) analytic | finite diff | elasticity")
for k,v in logR_th.items():
    h=1e-6*P[k]; Pp=dict(P); Pm=dict(P); Pp[k]+=h; Pm[k]-=h
    fd=(eta_c(R_A,Pp)-eta_c(R_A,Pm))/(2*h); an=v/D
    say(f"{k:4s} {an:+.5f} | {fd:+.5f} | {an*P[k]/ec:+.4f}")

# E2 explicit exponential rate and comparison bound
def J0(eta):
    a,mu=ab(eta); return np.array([[-P["g"],P["m"]*a*P["b"]],[a*P["c"],-mu]])
def rho(eta): return -np.max(np.linalg.eigvals(J0(eta)).real)
say("\n== E2: global exponential decay rate rho(eta) = -lambda_+(J0) ==")
u0=np.array([.3,.15]); fig,ax=plt.subplots(1,2,figsize=(10,3.8))
for k,eta in enumerate([0.75,0.95]):
    r=rho(eta); a,mu=ab(eta); approx=P["g"]*mu*(1-R_A(eta))/(P["g"]+mu)
    ts=np.linspace(0,200,801); bound=np.array([(expm(J0(eta)*t)@u0)[0] for t in ts])
    sol=solve_ivp(lambda t,z:rhsA(z,eta),(0,200),u0,method="DOP853",rtol=1e-10,atol=1e-14,dense_output=True)
    tb=ts[np.argmax(bound<0.01)]; ts_=ts[np.argmax(sol.sol(ts)[0]<0.01)]
    say(f"eta={eta}: R={R_A(eta):.4f}, rho={r:.5f}/day (approx gamma*mu(1-R)/(gamma+mu)={approx:.5f}); x<1%: actual day {ts_:.1f}, guaranteed-by day {tb:.1f}")
    ax[k].semilogy(ts,np.maximum(sol.sol(ts)[0],1e-16),label="$x(t)$ (nonlinear)"); ax[k].semilogy(ts,np.maximum(bound,1e-16),"--",label="upper bound $e^{J_0t}u_0$")
    ax[k].set_ylim(1e-8,1); ax[k].set_title(f"$\\eta={eta}$, $\\rho={r:.3f}$ d$^{{-1}}$"); ax[k].set_xlabel("t (days)"); ax[k].grid(alpha=.3)
ax[0].legend(fontsize=8); ax[0].set_ylabel("infectious humans")
for e in (ec+0.01,): say(f"eta=eta_c+0.01: rho={rho(e):.6f}/day, e-folding time {1/rho(e):.0f} days")
fig.tight_layout(); fig.savefig(OUT/"decay_bound.png",dpi=250); plt.close(fig)

# E3 nonlinear net response a=a0(1-phi*eta^k), mu=mu0(1+psi*eta^k)
phi=P["p"]/P["a0"]; psi=P["q"]/P["mu0"]
def Rk(eta,k):
    a=P["a0"]*(1-phi*eta**k); mu=P["mu0"]*(1+psi*eta**k); return P["m"]*a*a*P["b"]*P["c"]/(P["g"]*mu)
say("\n== E3: critical coverage for response shape k (k=1 is the paper's linear model) ==")
ks=[0.5,0.75,1.0,1.5,2.0,3.0]; vals=[]
for k in ks:
    v=brentq(lambda e:Rk(e,k)-1,0,1,xtol=1e-14); vals.append(v); say(f"k={k}: eta_c={v:.5f}")
fig,ax=plt.subplots(figsize=(5.2,3.6)); g=np.linspace(0,1,200)
for k in ks: ax.plot(g,[Rk(e,k) for e in g],label=f"k={k}")
ax.axhline(1,color="k",lw=.8); ax.set_xlabel("effective coverage $\\eta$"); ax.set_ylabel("$\\mathcal{R}(\\eta)$"); ax.legend(fontsize=7); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT/"response_shape.png",dpi=250); plt.close(fig)

# E4 waning coverage with periodic campaigns
Tc=1095.0; half=1500.0; dl=np.log(2)/half
say("\n== E4: waning nets, campaign every 1095 d, half-life 1500 d ==")
fig,ax=plt.subplots(1,2,figsize=(10,3.8))
for emax,col in ((0.90,"C0"),(0.75,"C3")):
    eta_t=lambda t: emax*np.exp(-dl*(t%Tc)); trough=emax*np.exp(-dl*Tc)
    def f(t,z): return rhsA(z,eta_t(t))
    ts=np.linspace(0,6*365,2200); z=np.empty((len(ts),2)); u=np.array([.3,.15]); z[0]=u
    for i in range(len(ts)-1):
        t0,t1=ts[i],ts[i+1]; s=solve_ivp(f,(t0,t1),z[i],method="RK45",rtol=1e-9,atol=1e-12); z[i+1]=s.y[:,-1]
    frac=np.mean([R_A(eta_t(t))>1 for t in ts])
    say(f"eta_max={emax}: trough={trough:.4f} (eta_c={ec:.4f}); fraction of time R>1 = {frac:.3f}; x(6y)={z[-1,0]:.5f}; max x after day 1095 = {z[ts>1095,0].max():.5f}")
    ax[0].plot(ts/365,[eta_t(t) for t in ts],col,label=f"$\\eta_{{max}}={emax}$"); ax[1].semilogy(ts/365,np.maximum(z[:,0],1e-12),col)
ax[0].axhline(ec,color="k",ls="--",lw=1,label="$\\eta_c$"); ax[0].legend(fontsize=8); ax[0].set_xlabel("years"); ax[0].set_ylabel("effective coverage")
ax[1].set_xlabel("years"); ax[1].set_ylabel("infectious humans $x(t)$"); ax[1].set_ylim(1e-9,1)
for x_ in ax: x_.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT/"waning.png",dpi=250); plt.close(fig)

# E5 exact scaling invariance
say("\n== E5: structural non-identifiability (exact scaling symmetries) ==")
kap,lam=1.3,1.5; Q=dict(P); Q["a0"]*=kap; Q["p"]*=kap; Q["m"]*=lam/kap; Q["b"]/=lam; Q["c"]/=kap
u0=np.array([.3,.15]); worst=0
for eta in (0.0,0.2,0.46,0.8):
    s1=solve_ivp(lambda t,z:rhsA(z,eta,P),(0,300),u0,method="DOP853",rtol=1e-12,atol=1e-14,dense_output=True)
    s2=solve_ivp(lambda t,z:rhsA(z,eta,Q),(0,300),u0,method="DOP853",rtol=1e-12,atol=1e-14,dense_output=True)
    tt=np.linspace(0,300,500); worst=max(worst,np.max(np.abs(s1.sol(tt)-s2.sol(tt))))
say(f"two parameter sets (a0,p,m,b,c differ by factors {kap},{lam}) -> max trajectory difference {worst:.2e}; R(0.46): {R_A(0.46,P):.8f} vs {R_A(0.46,Q):.8f}; b'={Q['b']:.4f}, c'={Q['c']:.4f}, m'={Q['m']:.4f}")
(OUT.parent/"results_extra.txt").write_text("\n".join(LOG)+"\n")
