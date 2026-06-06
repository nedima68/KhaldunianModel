from __future__ import annotations
"""
This module provides advanced policy analysis tools for the Khaldunian SD model, including:
1) Smooth (continuous) policy input functions (u_G(t), u_C(t)) using sigmoid transitions instead of step functions.
2) An updated 3-panel plotting function that visualizes key state variables and control inputs together in a clear layout.
3) An example usage function that demonstrates how to run a simulation 
    with the new smooth policy inputs and plot the results using the updated figure. 
    The control scenario implemented here is a smooth version of the previously defined "shock" scenario, 
    with gradual transitions in policy inputs around specified time points. 
    

This code is generated with the help of GPTv5.5 Pro and is modified, adapted and tailored to implement the required functionality 
It is intended to serve for educational and illustrative purposes.

"""

__author__ = "M. Nedim ALPDEMİR"
__copyright__ = "Copyright (C) 2026 M. Nedim ALPDEMİR"
__license__ = "GNU General Public License"
__version__ = "1.0.0"
__status__ = "development"
__date__ = "02/04/2026"
__deprecated__ = False


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from typing import Callable, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ------------------------------------------------------------
# 1) Smooth (continuous) policy inputs: u_G(t), u_C(t)
#    - step yerine sigmoid ile yumuşak rampalar
#    - isterseniz “tepe + azalma” gibi şekilleri de kurabilirsiniz
# ------------------------------------------------------------

def _sigmoid(t: float, t0: float, w: float) -> float:
    """0..1 arası yumuşak geçiş. w büyüdükçe geçiş daha yumuşak."""
    return 1.0 / (1.0 + np.exp(-(t - t0) / max(w, 1e-6)))


def smooth_piecewise_levels(
    t: float,
    levels: list[float],
    knots: list[float],
    width: float = 3.0
) -> float:
    """
    levels: [L0, L1, L2, ...] (parça parça hedef seviyeler)
    knots : [t1, t2, ...]     (L0->L1 geçişi t1 civarı, L1->L2 geçişi t2 civarı)
    width : geçiş yumuşaklığı (sigmoid genişliği)

    Sürekli fonksiyon üretir:
      y(t) = L0 + (L1-L0)*sig(t,t1) + (L2-L1)*sig(t,t2) + ...
    """
    if len(levels) != len(knots) + 1:
        raise ValueError("levels length must be knots length + 1")
    y = levels[0]
    for i, tk in enumerate(knots):
        y += (levels[i+1] - levels[i]) * _sigmoid(t, tk, width)
    return float(np.clip(y, 0.0, 1.0))


def control_scenario_shock_smooth(
    t: float,
    x: np.ndarray,
    p
) -> Tuple[float, float]:
    """
    Önceki 'shock' senaryosunun yumuşatılmış versiyonu.
    Örnek (3 faz):
      0–30  : düşük
      30–70 : u_G yükselir, u_C sınırlı yükselir
      70+   : u_C yükselir, u_G orta seviyeye iner

    NOT: levels/knots/width ile şekli istediğiniz gibi ayarlayın.
    """
    # u_G: 0.25 -> 0.65 -> 0.40 (yumuşak geçişlerle)
    u_G = smooth_piecewise_levels(
        t,
        levels=[0.25, 0.65, 0.40],
        knots=[30.0, 70.0],
        width=3.0
    )

    # u_C: 0.25 -> 0.30 -> 0.75 (yumuşak geçişlerle)
    u_C = smooth_piecewise_levels(
        t,
        levels=[0.25, 0.30, 0.75],
        knots=[30.0, 70.0],
        width=3.0
    )

    return u_G, u_C


# ------------------------------------------------------------
# 2) Updated 3-panel plot (your requested layout)
#    - Works with X shaped (N,7) or (N,8). If 8, last stock is C.
# ------------------------------------------------------------

def plot_policy_timeseries_updated(t: np.ndarray, X: np.ndarray, U: np.ndarray, title: str = ""):
    """
    X columns expected:
      (A,E,L,M,S,K,T) or (A,E,L,M,S,K,T,C)
    U columns:
      (u_G, u_C)
    """
    if X.shape[1] not in (7, 8):
        raise ValueError(f"Unexpected state size: X has {X.shape[1]} columns (expected 7 or 8).")

    A = X[:, 0]
    E = X[:, 1]
    L = X[:, 2]
    # M = X[:, 3]  # not plotted in this updated figure
    S = X[:, 4]
    K = X[:, 5]
    T = X[:, 6]
    uG = U[:, 0]
    uC = U[:, 1]

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.0), sharex=True)

    # --- Panel 1: Asabiyyah + Social Entropy
    axes[0].plot(t, A, lw=2.2, label="A (Asabiyyah)")
    axes[0].plot(t, S, lw=2.2, label="S (Social entropy)")
    axes[0].set_ylabel("Level")
    axes[0].set_title(title if title else "Policy scenario: core response (A & S)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best")

    # --- Panel 2: Luxury + Economy + Technology
    axes[1].plot(t, L, lw=2.0, label="L (Luxury)")
    axes[1].plot(t, E, lw=2.0, label="E (Economy)")
    axes[1].plot(t, T, lw=2.0, label="T (Technology)")
    axes[1].set_ylabel("Level")
    axes[1].set_title("Structural drivers (L, E, T)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="best")

    # --- Panel 3: u_G, u_C and Knowledge
    axes[2].plot(t, uG, lw=2.2, label=r"$u_G(t)$ (Top-down reform)")
    axes[2].plot(t, uC, lw=2.2, label=r"$u_C(t)$ (Bottom-up reform)")
    axes[2].plot(t, K,  lw=2.0, linestyle="--", label="K (Knowledge)")
    axes[2].set_xlabel("Time")
    axes[2].set_ylabel("Input / Level")
    axes[2].set_title("Control inputs and absorptive capacity (u_G, u_C, K)")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(loc="best")

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 3) Example usage with your existing simulator
#    - Replace import below with your actual engine module
# ------------------------------------------------------------

def run_updated_policy_plot():
    # Example: you already have simulate_haldun_extended in your engine
    # from SimulationEngine_GPT5_2_ADASImproved import simulate_haldun_extended, ModelParams, haldun_extended_rhs
    # OR if you use Umran-C version:
    # from SimulationEngine_GPT5_2_improved_C import simulate_haldun_extended, ModelParams, haldun_extended_rhs

    from engine.SimulationEngine_ADASImproved import simulate_haldun_extended, ModelParams, haldun_extended_rhs

    params = ModelParams()

    # x0 = [A,E,L,M,S,K,T]  (if you have C, then [A,E,L,M,S,K,T,C])
    x0 = np.array([0.7, 0.6, 0.25, 0.7, 0.3, 0.6, 0.3, 0.2], dtype=float)

    t, X, U = simulate_haldun_extended(
        T_end=110.0,
        params=params,
        control_func=control_scenario_shock_smooth,  # <-- smooth policy inputs
        #rhs_func=haldun_extended_rhs,
        x0=x0,
        num_points=1001,
    )

    plot_policy_timeseries_updated(
        t, X, U,
        title="Khaldunian SD: smooth reform inputs (updated 3-panel figure)"
    )


if __name__ == "__main__":
    run_updated_policy_plot()
