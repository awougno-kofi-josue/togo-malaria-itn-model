# Global Dynamics and Critical Insecticide-Treated Net Coverage for Malaria in Togo

Manuscript, parameter dataset, numerical simulation scripts, and Bayesian calibration scaffold accompanying:

> **Global Dynamics and Critical Insecticide-Treated Net Coverage for Malaria in Togo: A Mathematical Modelling Approach**  
> Kofi Yosua Awougno — Department of Mathematics, COMSATS University Islamabad (`ORCID: 0009-0004-1333-3557`)

---

## Repository Structure

```text
.
├── main.tex                     # LaTeX source of the manuscript
├── main.pdf                     # Compiled manuscript PDF
├── README.md                    # Repository documentation
├── results.txt                  # Numerical verification output (malaria_simulations.py)
├── results_togo_table.txt       # Togo baseline and critical-density output (togo_table_scenarios.py)
├── results_extra.txt            # Waning coverage, response shape, and sensitivity output (extra_experiments.py)
├── results_seasonal.txt         # Periodic coverage and Floquet multiplier output (seasonal_eta.py)
├── code/
│   ├── togo_table_scenarios.py  # Togo baseline scenarios, critical coverage, and vector density tables
│   ├── malaria_simulations.py   # Global stability (Lyapunov), decay bounds, NSFD vs Euler/RK4, and uncertainty checks
│   ├── extra_experiments.py     # Nonlinear net-response shapes, waning coverage, and implicit sensitivities
│   └── seasonal_eta.py          # Periodic ITN coverage and Floquet monodromy threshold computations
├── calibration/
│   ├── calibrate.py             # Bayesian calibration scaffold (--synthetic mode included)
│   ├── priors_template.csv      # Template for parameter prior specifications
│   └── togo_data_template.csv   # Template for district-level prevalence and coverage survey counts
├── data/
│   └── togo_parameter_table.csv # Author's derived Togolese parameter values and ranges (Supplementary Table S1)
└── figures/
    ├── togo_R_mc.png            # Reproduction number and critical vector density for Togo (Figure 1)
    ├── lyapunov.png             # Lyapunov function trajectories for R < 1 in Models A and B (Figure 2)
    ├── nsfd_vs_euler.png        # Large-step behaviour (h = 8 days): NSFD vs explicit Euler (Figure 3)
    ├── decay_bound.png          # Exponential decay comparison bound vs simulation (Figure 4)
    ├── response_shape.png       # Effect of nonlinear net-response exponents on critical coverage (Figure 5)
    ├── waning.png               # Waning coverage between distribution campaigns (Figure 6)
    ├── seasonal.png             # Seasonal coverage dynamics and Floquet comparison bound (Figure 7)
    └── uncertainty.png          # Prior-predictive critical coverage and P(R < 1) over table ranges (Figure 8)