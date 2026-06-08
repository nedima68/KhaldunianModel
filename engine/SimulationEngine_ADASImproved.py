
from __future__ import annotations
"""
This module contains the definition of an  Khaldunian system with 7 state variables (A, E, L, M, S, K, T) and 2 control inputs (u_G for top-down reform, u_C for grassroots reform).
The model is an extension of the original Ibn Khaldun model, incorporating additional feedbacks and interactions 
to capture more complex dynamics of social cohesion, economic vitality, luxury, legitimacy, social entropy, 
knowledge, and technology.

This code is the implementation of the Scial Dynamic Model inspired by Ibn Khaldun
as described in the paper titled "Harvesting Classical Insight on Social Change Via Computational Intelligence]{Harvesting Classical Insight Via Computational Intelligence: 
A Computational System Dynamics Model Inspired by Ibn Khaldun's Theory of Social Change" 
The code is generated with the help of GPTv5.5 Pro and is modified, adapted and tailored to implement the required functionality 

Since this is a conformal implementation of the model described in the paper, 
the code is structured to be modular and extensible, 
allowing for easy modifications and experimentation 
with different parameter values and control scenarios.  The engine strictly follows the 
equations and interactions described in the paper, so care should be taken 
when modifying the equations to ensure consistency 
with the theoretical framework. The user is advised to use 
examples in the analysis section of the paper as a reference for 
how to set up and run simulations using this engine. Experimentations should be done 
primarily by modifying the parameters (i.e. coefficients) rather than modifying the structure of the equations, 
to maintain the integrity of the model. 


Extended Khaldunian SD/ODE engine with an 8th stock:
    C = Civilized culture / Umran (Hadari Umran)

States:
    x = [A, E, L, M, S, K, T, C]

Notes:
- States are conceptually bounded to [0,1]. A projection helper (_clip01) is
  used inside the RHS to keep trajectories interpretable.

"""

__author__ = "M. Nedim ALPDEMİR"
__copyright__ = "Copyright (C) 2026 M. Nedim ALPDEMİR"
__license__ = "GNU General Public License"
__version__ = "1.0.0"
__status__ = "development"
__date__ = "02/04/2026"
__deprecated__ = False

from dataclasses import dataclass
from typing import Callable, Tuple, Optional
import numpy as np
from scipy.integrate import solve_ivp


# ----------------------------
# Parameters
# ----------------------------

@dataclass
class ModelParams:
    # Asabiyyah A
    c1: float = 0.60
    c2: float = 0.40
    c2C: float = 0.35
    c3: float = 0.55
    c4: float = 0.65
    # c1k: float = 0.40  # NEW: knowledge -> asabiyyah (institutional depth)

    # Economy E
    c5: float = 0.55
    c6: float = 0.50
    c7: float = 0.70
    e1: float = 0.35
    e2: float = 0.25   # NEW: civilization -> economy infrastructure

    # Luxury L
    c8: float = 0.50
    c9: float = 0.45
    c10: float = 0.35
    ell1: float = 0.25  # tech -> luxury, gated by (1-A)

    # Legitimacy M
    c11G: float = 0.50
    c11C: float = 0.35
    m1: float = 0.30
    c12: float = 0.55
    c13: float = 0.65

    # Entropy S
    c14: float = 0.35
    c15: float = 0.40
    c16: float = 0.45
    c17: float = 0.55
    c20: float = 0.30
    s1: float = 0.40
    s2: float = 0.25   # tech -> entropy, gated by (1-K)
    s3: float = 0.15   # NEW: complexity burden +s3*C*S (included)

    # Knowledge K
    k1: float = 0.35
    k2: float = 0.30
    k3: float = 0.45
    k4: float = 0.25
    k5: float = 0.20
    k6: float = 0.20
    k7: float = 0.20   # NEW: civilization -> knowledge institutional depth

    # Technology T
    t1: float = 0.35
    t2: float = 0.25
    t3: float = 0.45
    t4: float = 0.20
    t5: float = 0.20
    t6: float = 0.20   # NEW: civilization -> technology diffusion depth

    # Civilization / Umran C
    cC1: float = 0.35  # MA -> C
    cC2: float = 0.20  # E -> C
    cC3: float = 0.20  # K -> C
    cC4: float = 0.20  # T -> C
    cC5: float = 0.40  # S -> C decay
    cC6: float = 0.30  # L -> C decay


# ----------------------------
# Controls (examples; replace with your own if needed)
# ----------------------------

def control_scenario_baseline(t: float, x: np.ndarray, p: ModelParams) -> Tuple[float, float]:
    """Constant low reforms (u_G, u_C)."""
    return 0.25, 0.20

def control_scenario_shock(t: float, x: np.ndarray, p: ModelParams) -> Tuple[float, float]:
    """Example shock: step increase in top-down reform at t>=40."""
    uG, uC = 0.25, 0.20
    if t >= 40.0:
        uG = 0.55
    return uG, uC

def control_scenario_state_dependent(
    t: float,
    x: np.ndarray,
    p: ModelParams,
    Scrit: float = 0.4,
    u_low: Tuple[float, float] = (0.25, 0.20),
    u_high: Tuple[float, float] = (0.65, 0.55),
    gain: float = 3.0,
) -> Tuple[float, float]:
    """
    Entropy-triggered adaptive intervention:
    - below Scrit: low levels
    - above Scrit: ramp toward u_high with a smooth saturating function
    """
    S = float(x[4])
    if S < Scrit:
        return u_low

    z = min(1.0, max(0.0, gain * (S - Scrit)))
    uG = u_low[0] + z * (u_high[0] - u_low[0])
    uC = u_low[1] + z * (u_high[1] - u_low[1])
    return float(uG), float(uC)


# ----------------------------
# Helpers
# ----------------------------

VAR_NAMES = ["A", "E", "L", "M", "S", "K", "T", "C"]

def _clip01(x: np.ndarray) -> np.ndarray:
    """Project states into [0,1] (keeps interpretation stable)."""
    return np.clip(x, 0.0, 1.0)


def haldun_extended_rhs(
    t: float,
    x: np.ndarray,
    p: ModelParams,
    control_func: Callable[[float, np.ndarray, ModelParams], Tuple[float, float]] = control_scenario_shock,
) -> np.ndarray:
    """
    RHS compatible with solve_ivp:
        x = [A,E,L,M,S,K,T,C]
    """
    x = _clip01(np.asarray(x, dtype=float))
    A, E, L, M, S, K, T, C = map(float, x)
    uG, uC = control_func(float(t), x, p)
    uG, uC = float(uG), float(uC)

    # Asabiyyah A
    dA = (
        p.c1 * M * (1.0 - A)
        # + p.c1k * K * (1.0 - A) # NEW: knowledge -> asabiyyah (institutional depth)
        + p.c2 * E * (1.0 - A)
        + p.c2C * uC * (1.0 - A)
        - p.c3 * L * A
        - p.c4 * S * A
    )

    # Economy E (with civilizational infrastructure term)
    dE = (
        p.c5 * A * (1.0 - E)
        - p.c6 * L * E
        - p.c7 * S * E
        + p.e1 * T * (1.0 - E)
        + p.e2 * C * (1.0 - E)
    )

    # Luxury L (ADAS-improved: T->L gated by (1-A))
    dL = (
        p.c8 * E * (1.0 - L)
        - p.c9 * M * L
        - p.c10 * A * L
        + p.ell1 * T * (1.0 - L) * (1.0 - A)
    )

    # Legitimacy M
    dM = (
        p.c11G * uG * (1.0 - M)
        + p.c11C * uC * (1.0 - M)
        + p.m1 * K * (1.0 - M)
        - p.c12 * L * M
        - p.c13 * S * M
    )

    # Entropy S (ADAS-improved: T->S gated by (1-K); includes +s3*C*S)
    dS = (
        p.c14 * L
        + p.c15 * (1.0 - A)
        + p.c16 * (1.0 - M)
        - p.c17 * S
        - p.c20 * uC * S
        - p.s1 *  K * S 
        + p.s2 * T * (1.0 - K)
        + p.s3 * C * S
    )

    # Knowledge K (with civilizational depth term)
    dK = (
        p.k1 * A * (1.0 - K)
        + p.k2 * E * (1.0 - K)
        - p.k3 * S * K
        - p.k4 * L * K
        + p.k5 * uG * (1.0 - K)
        + p.k6 * uC * (1.0 - K)
        + p.k7 * C * (1.0 - K)
    )

    # Technology T (with civilizational diffusion/depth term)
    dT = (
        p.t1 * K * (1.0 - T)
        + p.t2 * E * (1.0 - T)
        - p.t3 * S * T
        + p.t4 * uG * (1.0 - T)
        + p.t5 * uC * (1.0 - T)
        + p.t6 * C * (1.0 - T)
    )

    # Civilization / Umran C
    dC = (
        p.cC1 * M * A * (1.0 - C)
        + p.cC2 * E * (1.0 - C)
        + p.cC3 * K * (1.0 - C)
        + p.cC4 * T * (1.0 - C)
        - p.cC5 * S * C
        - p.cC6 * L * C
    )

    return np.array([dA, dE, dL, dM, dS, dK, dT, dC], dtype=float)


def simulate_haldun_extended(
    T_end: float = 200.0,
    params: Optional[ModelParams] = None,
    control_func: Callable[[float, np.ndarray, ModelParams], Tuple[float, float]] = control_scenario_shock,
    x0: Optional[np.ndarray] = None,
    num_points: int = 1001,
    method: str = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      t: (N,)
      X: (N,8) columns [A,E,L,M,S,K,T,C]
      U: (N,2) columns [uG,uC]
    """
    p = params if params is not None else ModelParams()

    if x0 is None:
        # Default initial condition (keep within [0,1])
        x0 = np.array([0.55, 0.45, 0.25, 0.50, 0.20, 0.40, 0.35, 0.40], dtype=float)

    t_eval = np.linspace(0.0, float(T_end), int(num_points))

    def rhs_ivp(t, x):
        return haldun_extended_rhs(t, x, p, control_func=control_func)

    sol = solve_ivp(
        rhs_ivp,
        (0.0, float(T_end)),
        np.asarray(x0, dtype=float),
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    X = sol.y.T  # (N,8)

    # controls over time
    U = np.zeros((X.shape[0], 2), dtype=float)
    for i, (ti, xi) in enumerate(zip(sol.t, X)):
        uG, uC = control_func(float(ti), xi, p)
        U[i, 0] = float(uG)
        U[i, 1] = float(uC)

    return sol.t, X, U


# ----------------------------
# Plotting utilities (updated)
# ----------------------------

def plot_timeseries_panels(
    t: np.ndarray,
    X: np.ndarray,
    U: np.ndarray,
    out_png: Optional[str] = None,
    Scrit: float = 0.4,
) -> None:
    """
    5 stacked panels:
      A, M, S, C, controls(uG,uC)
    """
    import matplotlib.pyplot as plt

    idx = {v: i for i, v in enumerate(VAR_NAMES)}
    fig, axes = plt.subplots(5, 1, figsize=(10.5, 11.5), sharex=True)

    for ax, v in zip(axes[:4], ["A", "M", "S", "C"]):
        ax.plot(t, X[:, idx[v]], linewidth=2.2)
        ax.set_ylabel(v)
        if v == "S":
            ax.axhline(Scrit, linestyle=":", linewidth=1.6)
        ax.grid(True, alpha=0.25)

    axes[4].plot(t, U[:, 0], linewidth=2.0, label=r"$u_G$")
    axes[4].plot(t, U[:, 1], linewidth=2.0, label=r"$u_C$")
    axes[4].set_ylabel("controls")
    axes[4].set_xlabel("time")
    axes[4].grid(True, alpha=0.25)
    axes[4].legend(loc="best", ncols=2)

    fig.suptitle("Extended Khaldunian Model with Civilization Stock C (Umran)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if out_png:
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def plot_phase(
    X: np.ndarray,
    xvar: str = "C",
    yvar: str = "S",
    out_png: Optional[str] = None,
    Scrit: float = 0.4,
) -> None:
    """Simple phase portrait."""
    import matplotlib.pyplot as plt

    idx = {v: i for i, v in enumerate(VAR_NAMES)}
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 6.3))
    ax.plot(X[:, idx[xvar]], X[:, idx[yvar]], linewidth=2.2)
    ax.set_xlabel(xvar)
    ax.set_ylabel(yvar)
    if yvar == "S":
        ax.axhline(Scrit, linestyle=":", linewidth=1.3)
    ax.grid(True, alpha=0.25)
    ax.set_title(f"Phase Plot: {xvar}–{yvar}")
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
    else:
        plt.show()

if __name__ == "__main__":
    # Example usage
    t, X, U = simulate_haldun_extended()
    plot_timeseries_panels(t, X, U)
    plot_phase(X, xvar="C", yvar="S")