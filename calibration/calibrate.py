"""Bayesian calibration scaffold for Model A (equilibrium-prevalence likelihood).

Usage
  python calibrate.py --synthetic            # recovery test on simulated data (no Togo data)
  python calibrate.py --data my_togo.csv --priors priors.csv --draws 60000

Likelihood: k_i ~ Binomial(n_i, x*(eta_i; theta))  [x* = endemic equilibrium of Model A]
Prior: independent uniform on [low, high] (replace with informative priors from entomology!)
Sampler: adaptive random-walk Metropolis (educational; use Stan/PyMC for production).

IDENTIFIABILITY: equilibrium prevalence depends on theta only through (R(eta), g, a*c, m*a*b), so the
individual entomological parameters are NOT separately identified (see the wide marginal posteriors in
--synthetic mode). The critical coverage eta_c, however, is where x*(eta) reaches 0, so it IS well
constrained IF the data span coverage levels on both sides of eta_c with adequate sample sizes. This
holds for simulated data from the true model; real data add misspecification, reporting bias and
spatial/seasonal confounding, which must be modelled before any policy use.
"""
import argparse, csv
import numpy as np
from scipy.optimize import brentq
NAMES = ["a0", "b", "c", "m", "g", "mu0", "p", "q"]
DEF = dict(zip(NAMES, [(.2,.4),(.2,.8),(.1,.8),(1,4),(.05,.2),(.05,.2),(.2,.29),(.05,.3)]))

def xstar(eta, th):
    a0, b, c, m, g, mu0, p, q = th; a = a0 - p*eta; mu = mu0 + q*eta
    R = m*a*a*b*c/(g*mu)
    return max(1e-9, g*mu*(R-1)/(a*c*(g+m*a*b))) if R > 1 else 1e-9
def eta_c(th):
    a0, b, c, m, g, mu0, p, q = th
    R = lambda e: m*(a0-p*e)**2*b*c/(g*(mu0+q*e))
    return brentq(lambda e: R(e)-1, 0, 1) if R(0) > 1 > R(1) else np.nan
def loglik(th, eta, n, k):
    x = np.array([xstar(e, th) for e in eta]); x = np.clip(x, 1e-9, 1-1e-9)
    return float(np.sum(k*np.log(x) + (n-k)*np.log(1-x)))
def metropolis(eta, n, k, lo, hi, draws, rng):
    th = (lo+hi)/2; ll = loglik(th, eta, n, k); cov = np.diag(((hi-lo)*0.05)**2); out = []; acc = 0
    for i in range(draws):
        prop = rng.multivariate_normal(th, cov)
        if np.all(prop > lo) and np.all(prop < hi) and prop[0] >= prop[6]:
            llp = loglik(prop, eta, n, k)
            if np.log(rng.random()) < llp - ll: th, ll = prop, llp; acc += 1
        out.append(th.copy())
        if i in (2000, 5000, 10000): cov = 2.38**2/len(th)*np.cov(np.array(out[i//2:]).T) + 1e-10*np.eye(len(th))
    return np.array(out), acc/draws
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data"); ap.add_argument("--priors"); ap.add_argument("--draws", type=int, default=40000)
    A = ap.parse_args(); rng = np.random.default_rng(1)
    lo = np.array([DEF[s][0] for s in NAMES]); hi = np.array([DEF[s][1] for s in NAMES])
    if A.priors:
        rows = {r["parameter"]: r for r in csv.DictReader(open(A.priors))}
        lo = np.array([float(rows[s]["low"]) for s in NAMES]); hi = np.array([float(rows[s]["high"]) for s in NAMES])
    if A.synthetic:
        truth = np.array([.30, .50, .50, 2.0, .10, .10, .25, .15])
        eta = np.linspace(0.05, 0.85, 12); n = np.full(12, 800)
        k = rng.binomial(n, [xstar(e, truth) for e in eta]); print("synthetic truth eta_c =", round(eta_c(truth), 4))
    else:
        rows = [r for r in csv.DictReader(l for l in open(A.data) if not l.startswith("#"))]
        eta = np.array([float(r["eta"]) for r in rows]); n = np.array([float(r["n_tested"]) for r in rows]); k = np.array([float(r["n_positive"]) for r in rows])
    ch, acc = metropolis(eta, n, k, lo, hi, A.draws, rng); ch = ch[A.draws//2:]
    ecs = np.array([eta_c(t) for t in ch[::20]]); ecs = ecs[np.isfinite(ecs)]
    print(f"acceptance {acc:.2f}; posterior eta_c 2.5/50/97.5% = {np.quantile(ecs,[.025,.5,.975]).round(3)}")
    for i, s in enumerate(NAMES): print(f"  {s:4s} mean {ch[:,i].mean():.3f}  95% [{np.quantile(ch[:,i],.025):.3f}, {np.quantile(ch[:,i],.975):.3f}]")
if __name__ == "__main__": main()
