"""Model A with the Togolese parameter table (point values derived by the author from survey data).
HBR = 17.5 bites/person/night is an ASSUMED mean (midpoint of the measured range 0-35). p, q in 1/day."""
import numpy as np
from scipy.optimize import brentq
TAB=dict(a0=0.32,b=0.5,c=0.4,g=0.10,mu0=0.10,p=0.25,q=0.15,sigma=1/11); HBR=17.5
def aa(e,P): return P["a0"]-P["p"]*e
def mu(e,P): return P["mu0"]+P["q"]*e
def R(e,P,m,B=False):
    r=m*aa(e,P)**2*P["b"]*P["c"]/(P["g"]*mu(e,P)); return r*P["sigma"]/(P["sigma"]+mu(e,P)) if B else r
def etac(P,m,B=False): return brentq(lambda e:R(e,P,m,B)-1,0,1) if R(0,P,m,B)>1>R(1,P,m,B) else np.nan
def xs(e,P,m):
    a,u=aa(e,P),mu(e,P); r=R(e,P,m); return max(0,P["g"]*u*(r-1)/(a*P["c"]*(P["g"]+m*a*P["b"])))
def mc(e,P): return P["g"]*mu(e,P)/(aa(e,P)**2*P["b"]*P["c"])
L=[]
def say(s=""): print(s); L.append(s)
m=HBR/TAB["a0"]; say(f"m=HBR/a0={m:.4f}")
say(f"Model A: R(0)={R(0,TAB,m):.2f}; R(0.631)={R(0.631,TAB,m):.2f}; R(1)={R(1,TAB,m):.3f}")
say(f"Model B (EIP 11 d): R(0)={R(0,TAB,m,True):.2f}; R(0.631)={R(0.631,TAB,m,True):.3f}; R(1)={R(1,TAB,m,True):.3f}; eta_c={etac(TAB,m,True):.4f}")
say("critical vector density m_c(eta)=g*mu/(a^2 b c):")
for e in (0,0.631,0.8,1.0): say(f"  eta={e}: m_c={mc(e,TAB):.3f} (HBR_c={mc(e,TAB)*TAB['a0']:.3f}); required cut of m from {m:.1f}: {100*(1-mc(e,TAB)/m):.1f}%")
say("HBR -> eta_c (Model A):")
for h in (0.8,1.6,3.2,6.4,8.16,17.5,35):
    mv=h/TAB["a0"]; e=etac(TAB,mv); say(f"  HBR={h:5.2f}: m={mv:6.2f}, R(0)={R(0,TAB,mv):7.2f}, R(1)={R(1,TAB,mv):.3f}, eta_c={'none' if np.isnan(e) else f'{e:.4f}'}")
say(f"x*(0.631)={xs(0.631,TAB,m):.3f}; x*(0)={xs(0,TAB,m):.3f}; x*(1)={xs(1,TAB,m):.3f}")
say("Effective biting at eta=1: a(1)=%.3f (reduction %.1f%%); mu(1)=%.3f (x%.1f)"%(aa(1,TAB),100*TAB['p']/TAB['a0'],mu(1,TAB),mu(1,TAB)/TAB['mu0']))
say("Range sensitivity of R(1) at HBR=17.5:")
for k,v in (("p",.20),("p",.29),("q",.05),("q",.30)):
    P=dict(TAB); P[k]=v; say(f"  {k}={v}: R(1)={R(1,P,m):.3f}")
say("Table m reference range 1-4 -> eta_c: "+", ".join(f"m={mv}: {etac(TAB,mv):.4f}" for mv in (1,2,2.5,4)))
from pathlib import Path as _P
_P(__file__).resolve().parent.parent.joinpath("results_togo_table.txt").write_text("\n".join(L)+"\n")

# figure: R(eta) for several HBR and critical vector density
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
OUT=Path(__file__).resolve().parent.parent/"figures"; g=np.linspace(0,1,200)
fig,ax=plt.subplots(1,2,figsize=(10,3.8))
for h in (0.8,3.2,8.16,17.5,35): ax[0].semilogy(g,[R(e,TAB,h/TAB["a0"]) for e in g],label=f"HBR={h}")
ax[0].axhline(1,color="k",lw=.8); ax[0].axvline(0.631,color="gray",ls=":",lw=1); ax[0].set_xlabel("effective coverage $\\eta$"); ax[0].set_ylabel("$\\mathcal{R}_A(\\eta)$"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
ax[1].plot(g,[mc(e,TAB) for e in g],label="$m_c(\\eta)$"); ax[1].axhline(m,color="C3",ls="--",label=f"$m$ at HBR=17.5 ({m:.1f})"); ax[1].set_yscale("log")
ax[1].set_xlabel("effective coverage $\\eta$"); ax[1].set_ylabel("vector density $m$"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT/"togo_R_mc.png",dpi=250); plt.close(fig)
