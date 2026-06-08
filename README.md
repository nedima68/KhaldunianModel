# KhaldunianModel

`KhaldunianModel` is a Python research codebase for simulating an extended Ibn Khaldun-inspired system dynamics model of social change. The repository translates a classical historical-sociological framework into a coupled nonlinear ODE system and uses that engine to explore reform scenarios, sensitivity, uncertainty, and intervention timing.

This code accompanies the manuscript:

> *Harvesting Classical Insight Via Computational Intelligence: A Computational System Dynamics Model Inspired by Ibn Khaldun's Theory of Social Change*

The model is designed for exploratory computational social science rather than point forecasting. Its main purpose is to make the structure of the proposed theory executable, inspectable, and experiment-friendly.

## Research Scope

The model represents the interaction of eight state variables:

- `A`: asabiyyah / social cohesion
- `E`: economic vitality
- `L`: luxury / overconsumption
- `M`: legitimacy / justice
- `S`: social entropy
- `K`: knowledge
- `T`: technology
- `C`: civilized culture / Umran

Two reform inputs are used to probe policy response:

- `u_G(t)`: top-down institutional reform
- `u_C(t)`: bottom-up civil-society reform

The codebase supports four main analysis families that are also reflected in the companion manuscript:

- smooth reform-input policy scenarios
- tornado sensitivity analysis
- Monte Carlo analysis with threshold-triggered randomized reform
- delayed reactive versus preventive intervention analysis

## Repository Structure

```text
KhaldunianModel/
├── analysis/
│   ├── MonteCarlo_advanced.py
│   ├── Policy_Analysis_Advanced.py
│   ├── Tornado_Analysis.py
│   └── delayed_reform_intervention.py
├── engine/
│   └── SimulationEngine_ADASImproved.py
├── .gitignore
├── CITATION.cff
├── PUBLISHING_CHECKLIST.md
└── requirements.txt
```

## Engine and Analyses

The simulation engine in [`engine/SimulationEngine_ADASImproved.py`](engine/SimulationEngine_ADASImproved.py) defines:

- the model parameter dataclass `ModelParams`
- the nonlinear right-hand side for the eight-state ODE system
- baseline, shock, and state-dependent control functions
- simulation utilities built on `scipy.integrate.solve_ivp`
- helper plotting utilities for time series and phase plots

The Engine code is the implementation of the Social Dynamic Model inspired by Ibn Khaldun
as described in the manuscript mentioned above. Since it is a conformal implementation of the model described in the paper, the engine strictly follows the 
equations and interactions described in the paper, so care should be taken 
when modifying the equations to ensure consistency 
with the theoretical framework. The user is advised to use 
examples in the analysis folder as a reference for 
how to set up and run simulations using this engine. Experimentations should be done 
primarily by modifying the parameters (i.e. coefficients) rather than modifying the structure of the equations to maintain the integrity of the model. 


The analysis scripts in [`analysis/`](analysis) use that engine to generate figures and scenario outputs:

- [`analysis/Policy_Analysis_Advanced.py`](analysis/Policy_Analysis_Advanced.py): smooth multi-phase reform inputs and a three-panel policy figure
- [`analysis/Tornado_Analysis.py`](analysis/Tornado_Analysis.py): one-at-a-time parameter perturbation and tornado charts
- [`analysis/MonteCarlo_advanced.py`](analysis/MonteCarlo_advanced.py): uncertainty experiments with randomized threshold-triggered reform
- [`analysis/delayed_reform_intervention.py`](analysis/delayed_reform_intervention.py): comparison of passive, delayed reactive, and preventive interventions

## Installation

Create a virtual environment if you want an isolated setup, then install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Main dependencies:

- `numpy`
- `scipy`
- `matplotlib`
- `pandas`

## Quick Start

Run the scripts from the repository root.

Policy scenario figure:

```bash
python analysis/Policy_Analysis_Advanced.py
```

Tornado sensitivity analysis:

```bash
python analysis/Tornado_Analysis.py
```

Monte Carlo analysis:

```bash
python analysis/MonteCarlo_advanced.py
```

Delayed reactive vs preventive intervention:

```bash
python analysis/delayed_reform_intervention.py --save_fig --out_dir results
```

Notes:

- `MonteCarlo_advanced.py` can be computationally heavy because the default example runs many simulations.
- `delayed_reform_intervention.py` also writes CSV summaries in addition to the figure when output saving is enabled.
- Most scripts can be edited directly to change initial conditions, thresholds, parameter ranges, time horizon, and output paths.

## Model Interpretation

The repository operationalizes a conceptual argument rather than claiming a final calibrated empirical model. In the manuscript framing, the main questions are structural:

- how cohesion, legitimacy, economy, luxury, knowledge, technology, entropy, and Umran interact through feedback
- which parameters act as dominant structural levers
- whether reform timing matters as much as reform magnitude
- under what conditions recovery remains fragile even when collapse is prevented

The simulations are therefore best read as scenario experiments and structural diagnostics.

## Reproducibility and Publication Notes

- The code is organized so the `analysis/` scripts can run from this repository without depending on the larger local workspace they were originally developed in.
- The manuscript-facing explanation in this repository is based on the local companion paper draft `Ibn_Haldun_SystemDyn_Springer-v3`.
- Before a public GitHub release, review [`PUBLISHING_CHECKLIST.md`](PUBLISHING_CHECKLIST.md), especially the license decision and paper-link update.

## Citation

If you use this repository in academic work, please cite the software and the related manuscript. A starter citation file is included in [`CITATION.cff`](CITATION.cff).
