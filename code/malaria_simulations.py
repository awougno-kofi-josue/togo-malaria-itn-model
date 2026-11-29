"""Verification experiments for the revised Ross-Macdonald / ITN paper.

Model A (two-dimensional):   x' = m a b y (1-x) - g x ,  y' = a c x (1-y) - mu y
Model B (with extrinsic incubation, SEI vector): states (x, e, z), s = 1-e-z.
a = a0 - p*eta, mu = mu0 + q*eta.

All parameter values are ILLUSTRATIVE (not calibrated to Togo).
Run:  python malaria_simulations.py   (writes ../figures/*.png and results.txt)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)
PAR = dict(a0=0.32, b=0.50, c=0.40, m=2.5, g=0.10, mu0=0.10, p=0.25, q=0.15,
           sigma=1.0 / 11.0)  # sigma = 1/(extrinsic incubation period, days); m=2.5 = midpoint of the table reference range 1-4
rng = np.random.default_rng(20261129)
LOG = []
def say(s=""):
    print(s); LOG.append(s)

# ---------- model A ----------
def ab(eta, P=PAR):
    return P["a0"] - P["p"] * eta, P["mu0"] + P["q"] * eta
def rhsA(u, eta, P=PAR):
    x, y = u; a, mu = ab(eta, P)
    return np.array([P["m"]*a*P["b"]*y*(1-x) - P["g"]*x, a*P["c"]*x*(1-y) - mu*y])
def R_A(eta, P=PAR):
    a, mu = ab(eta, P); return P["m"]*a*a*P["b"]*P["c"]/(P["g"]*mu)
def V_A(u, eta, P=PAR):                      # Lyapunov function of Theorem 2
    a, mu = ab(eta, P); return u[..., 0] + P["m"]*a*P["b"]/mu*u[..., 1]
def xstar_A(eta, P=PAR):
    a, mu = ab(eta, P); R = R_A(eta, P)
    return max(0.0, P["g"]*mu*(R-1)/(a*P["c"]*(P["g"]+P["m"]*a*P["b"])))

# ---------- model B ----------
def rhsB(u, eta, P=PAR):
    x, e, z = u; a, mu = ab(eta, P); s = 1-e-z; sg = P["sigma"]
    return np.array([P["m"]*a*P["b"]*z*(1-x) - P["g"]*x,
                     a*P["c"]*x*s - (sg+mu)*e, sg*e - mu*z])
def R_B(eta, P=PAR):
    a, mu = ab(eta, P); sg = P["sigma"]
    return P["m"]*a*a*P["b"]*P["c"]*sg/(P["g"]*mu*(sg+mu))
def V_B(u, eta, P=PAR):
    a, mu = ab(eta, P); sg = P["sigma"]; be = P["m"]*a*P["b"]/mu
    return u[..., 0] + be*sg/(sg+mu)*u[..., 1] + be*u[..., 2]

def eta_c(R, P=PAR):
    """Unique root of R(eta)=1 in (0,1) (R is strictly decreasing); nan if none."""
    if not (R(0.0, P) > 1 > R(1.0, P)): return np.nan
    return brentq(lambda t: R(t, P) - 1.0, 0.0, 1.0, xtol=1e-14)
def eta_c_quadratic(P=PAR):
    A2 = P["m"]*P["b"]*P["c"]*P["p"]**2
    A1 = -(2*P["m"]*P["a0"]*P["p"]*P["b"]*P["c"] + P["g"]*P["q"])
    A0 = P["m"]*P["a0"]**2*P["b"]*P["c"] - P["g"]*P["mu0"]
    return (-A1 - np.sqrt(A1*A1 - 4*A2*A0))/(2*A2)

# ---------- integrators ----------
def rk4(f, u, h, eta, P=PAR):
    k1 = f(u, eta, P); k2 = f(u+.5*h*k1, eta, P); k3 = f(u+.5*h*k2, eta, P); k4 = f(u+h*k3, eta, P)
    return u + h/6*(k1+2*k2+2*k3+k4)
def euler(f, u, h, eta, P=PAR): return u + h*f(u, eta, P)
def nsfd_A(u, h, eta, P=PAR):
    """Positivity-preserving semi-implicit scheme (Theorem 3)."""
    x, y = u; a, mu = ab(eta, P); ib = P["m"]*a*P["b"]*y; ic = a*P["c"]*x
    return np.array([(x + h*ib)/(1 + h*(ib + P["g"])), (y + h*ic)/(1 + h*(ic + mu))])
def run(step, u0, T, h, *args):
    n = int(round(T/h)); out = np.empty((n+1, len(u0))); out[0] = u0
    for i in range(n): out[i+1] = step(out[i], h, *args)
    return np.linspace(0, T, n+1), out

# ---------- experiments ----------
def exp_threshold():
    ec = eta_c(R_A)
    say("== Threshold ==")
    say(f"Model A: eta_c (root-finder) = {ec:.8f}; quadratic formula = {eta_c_quadratic():.8f}")
    say(f"Model A: R(0)={R_A(0):.5f}, R(1)={R_A(1):.5f}")
    ecB = eta_c(R_B)
    say(f"Model B (EIP={1/PAR['sigma']:.0f} d): R(0)={R_B(0):.5f}, R(1)={R_B(1):.5f}, eta_c={ecB:.8f}")
    return ec, ecB

def exp_lyapunov(ec, ecB):
    say("\n== Lyapunov monotonicity (Theorems 2 and 3) ==")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (name, f, V, R, e0, dim) in enumerate([
            ("A", rhsA, V_A, R_A, ec + 0.01, 2), ("B", rhsB, V_B, R_B, ecB + 0.01, 3)]):
        worst = 0.0
        for j in range(300):
            if dim == 2: u = rng.random(2)
            else:
                x = rng.random(); e = rng.random(); z = rng.random()*(1-e); u = np.array([x, e, z])
            _, tr = run(lambda w, h, eta: rk4(f, w, h, eta), u, 600, 0.05, e0)
            v = V(tr, e0)
            worst = max(worst, np.max(np.diff(v)))
            if j < 12: ax[k].semilogy(np.linspace(0, 600, len(v)), np.maximum(v, 1e-300), lw=1)
        say(f"Model {name}, eta={e0:.4f} (R={R(e0):.4f}<1): max increment of V over 300 random starts = {worst:.2e}")
        ax[k].set_title(f"Model {name}: $V(t)$, $R={R(e0):.3f}<1$"); ax[k].set_xlabel("t (days)"); ax[k].set_ylim(1e-12, 2)
        ax[k].grid(alpha=.3)
    ax[0].set_ylabel("Lyapunov function $V$")
    fig.tight_layout(); fig.savefig(OUT/"lyapunov.png", dpi=250); plt.close(fig)

def exp_nsfd():
    say("\n== Large step sizes: explicit Euler vs NSFD (Model A, R>1 and R<1) ==")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (eta, h) in enumerate([(0.0, 8.0), (0.80, 8.0)]):
        u0 = np.array([0.3, 0.15])
        t, ue = run(lambda w, hh, e: euler(rhsA, w, hh, e), u0, 200, h, eta)
        t, un = run(lambda w, hh, e: nsfd_A(w, hh, e), u0, 200, h, eta)
        ref = solve_ivp(lambda t, z: rhsA(z, eta), (0, 200), u0, method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True)
        say(f"eta={eta}, h={h}: Euler min state = {ue.min():.3f}, max = {ue.max():.3f}; "
            f"NSFD min = {un.min():.3e}, max = {un.max():.3f}; x(200) ODE={ref.y[0,-1]:.5f}, NSFD={un[-1,0]:.5f}")
        ax[k].plot(t, ue[:, 0], "o-", ms=3, label="explicit Euler")
        ax[k].plot(t, un[:, 0], "s-", ms=3, label="NSFD")
        ax[k].plot(ref.t, ref.y[0], "k--", lw=1, label="DOP853")
        ax[k].set_title(f"$\\eta={eta}$, $R={R_A(eta):.2f}$, $h={h}$ d"); ax[k].set_xlabel("t (days)"); ax[k].grid(alpha=.3)
        ax[k].set_ylim(-1.2, 1.2)
    ax[0].set_ylabel("$x(t)$"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"nsfd_vs_euler.png", dpi=250); plt.close(fig)
    # empirical order of NSFD
    eta, T = 0.2, 40.0; u0 = np.array([0.3, 0.15])
    ref = solve_ivp(lambda t, z: rhsA(z, eta), (0, T), u0, method="DOP853", rtol=1e-13, atol=1e-15).y[:, -1]
    hs = np.array([1, .5, .25, .125, .0625]); err = {"Euler": [], "RK4": [], "NSFD": []}
    for h in hs:
        err["Euler"].append(np.linalg.norm(run(lambda w, hh, e: euler(rhsA, w, hh, e), u0, T, h, eta)[1][-1]-ref))
        err["RK4"].append(np.linalg.norm(run(lambda w, hh, e: rk4(rhsA, w, hh, e), u0, T, h, eta)[1][-1]-ref))
        err["NSFD"].append(np.linalg.norm(run(lambda w, hh, e: nsfd_A(w, hh, e), u0, T, h, eta)[1][-1]-ref))
    for k in err: say(f"observed order {k}: {np.polyfit(np.log(hs), np.log(err[k]), 1)[0]:.3f}")

def sample(N):
    """PRIOR-PREDICTIVE draws over the Togo-table ranges (uniform). m = HBR/a0 with HBR~U(0.5,35) bites/person/night."""
    lo = dict(a0=.22, b=.20, c=.10, g=.05, mu0=.05, p=.20, q=.05)
    hi = dict(a0=.45, b=.80, c=.80, g=.20, mu0=.20, p=.29, q=.30)
    out = []
    while len(out) < N:
        P = {k: rng.uniform(lo[k], hi[k]) for k in lo}; P["m"] = rng.uniform(0.5, 35.0)/P["a0"]
        P["sigma"] = 1/rng.uniform(8, 14)
        if P["p"] <= P["a0"]: out.append(P)
    return out

def exp_uncertainty(N=20000):
    say("\n== Prior-predictive uncertainty of the threshold (illustrative priors) ==")
    S = sample(N); grid = np.linspace(0, 1, 101)
    ecs = np.array([eta_c(R_B, P) for P in S])
    prob = np.array([[R_B(e, P) < 1 for P in S[:4000]] for e in grid]).mean(axis=1)
    ok = np.isfinite(ecs)
    say(f"Model B: P(R(0)>1 and R(1)<1) = {ok.mean():.3f}; P(R(1)>=1, nets alone insufficient) = {np.mean([R_B(1.0,P)>=1 for P in S]):.3f}; among threshold-admitting draws eta_c quantiles 2.5/50/97.5% = "
        f"{np.quantile(ecs[ok], .025):.3f} / {np.quantile(ecs[ok], .5):.3f} / {np.quantile(ecs[ok], .975):.3f}")
    say(f"P(R<1) at eta=0.63: {np.interp(.63, grid, prob):.3f}; at 0.80: {np.interp(.80, grid, prob):.3f}; at 1.0: {prob[-1]:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist(ecs[ok], bins=50, density=True); ax[0].set_xlabel("critical coverage $\\eta_c$"); ax[0].set_ylabel("density")
    ax[0].set_title("Prior-predictive $\\eta_c$ (Model B)")
    ax[1].plot(grid, prob); ax[1].set_xlabel("effective coverage $\\eta$"); ax[1].set_ylabel("$P(\\mathcal{R}<1)$")
    ax[1].set_title("Probability of subcritical transmission"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT/"uncertainty.png", dpi=250); plt.close(fig)
    # PRCC-like rank sensitivity of R_B(0.5)
    keys = ["a0","b","c","m","g","mu0","p","q","sigma"]
    X = np.array([[P[k] for k in keys] for P in S[:5000]]); Y = np.array([R_B(0.5, P) for P in S[:5000]])
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    say("Spearman rank correlation of R(0.5) with parameters:")
    for i, k in enumerate(keys): say(f"  {k:6s} {np.corrcoef(rk(X[:, i]), rk(Y))[0, 1]:+.3f}")

def exp_trajectories(ec):
    say("\n== Time-to-below-1% for Model A (illustrative) ==")
    for eta in (ec + 0.01, 0.75, 0.95):
        t, u = run(lambda w, h, e: rk4(rhsA, w, h, e), np.array([.3, .15]), 365, 0.1, eta)
        idx = np.argmax(u[:, 0] < 0.01) if (u[:, 0] < 0.01).any() else None
        say(f"eta={eta:.4f}: x(365)={u[-1,0]:.5f}; first day with x<1%: {t[idx] if idx is not None else 'never within 365 d'}")

if __name__ == "__main__":
    ec, ecB = exp_threshold(); exp_lyapunov(ec, ecB); exp_nsfd(); exp_uncertainty(); exp_trajectories(ec)
    (OUT.parent/"results.txt").write_text("\n".join(LOG)+"\n")
