# Global Dynamics and Critical Insecticide-Treated Net Coverage for Malaria in Togo

Manuscript, parameter dataset, numerical scripts and calibration scaffold accompanying:

> **Global Dynamics and Critical Insecticide-Treated Net Coverage for Malaria in Togo: A Mathematical Modelling Approach**
> Kofi Yosua Awougno — Department of Mathematics, COMSATS University Islamabad (ORCID: 0009-0004-1333-3557)
> Supervisor: Dr. Saqib Zia

## Contents
```
main.tex / main.pdf          manuscript (two-column article)
data/togo_parameter_table.csv   Togolese parameter table (Supplementary Table S1)
code/togo_table_scenarios.py    Togo baseline, critical vector density, HBR -> critical coverage
code/malaria_simulations.py     Lyapunov checks, Euler/NSFD/RK4, prior-predictive uncertainty
code/extra_experiments.py       sensitivities, decay rates, response shape, waning coverage, scaling invariance
code/seasonal_eta.py            seasonal coverage: Floquet multiplier analysis
calibration/                    Bayesian calibration scaffold (simulated-data test; templates for real data)
figures/                        all figures of the article
results*.txt                    raw output of the scripts (numbers quoted in the article)
run_all.sh                      reproduces everything and compiles the PDF
```

## Reproduce
```
pip install -r requirements.txt
./run_all.sh
```
Python 3.10+ and a LaTeX distribution (pdflatex, latexmk) are needed. Random seeds are fixed.

## Notes
- Togolese parameters are point values derived by the author from survey data; the human-biting rate (HBR = 17.5 bites/person/night) is an assumed mean of a measured range; p and q are in day^-1.
- The reference-density scenario m = 2.5 (midpoint of the table range 1–4) is used for the numerical verification of the theorems because they require R(1) < 1.
- Calibration with real survey counts is not included: `calibration/calibrate.py` is tested on simulated data only.

## License
MIT (see `LICENSE.txt`).
