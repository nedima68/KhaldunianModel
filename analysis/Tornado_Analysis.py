from __future__ import annotations
"""
This module contains a tornado analysis function for the extended Khaldunian model with an 8th stock (C - Civilized culture / Umran).
The tornado_analysis function systematically perturbs key parameters and measures their impact on a chosen metric (e.g., mean Asabiyyah or mean Entropy) to identify which parameters have the most influence on the outcome.
The plot_tornado function visualizes the results in a tornado chart style, showing the range of impact for each parameter.
The run_tornado_umran function serves as an end-to-end runner that executes the tornado analysis and generates the plot, with bilingual support for Turkish and English.    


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

import os
import copy
import importlib.util
from dataclasses import asdict
from pathlib import Path
import sys
from typing import Callable, Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.SimulationEngine_ADASImproved import (
    simulate_haldun_extended,
    ModelParams,
    control_scenario_state_dependent,
    control_scenario_baseline)

# ------------------------------------------------------------
# 2) Bilingual label dictionary
# ------------------------------------------------------------
def get_labels(lang: str = "TR", baseParam: str = "A") -> Dict[str, str]:
    lang = lang.upper().strip()
    if lang == "EN":
        refParam = "Asabiyya" if baseParam == "A" else "Entropy"
        title = f"Tornado Analysis: Parameter Influence on Final {refParam}" 
        xlabel = f"Change in Mean {refParam}"
        return {
            "title": title + " (Perturbation: ±{pct}%)",
            "xlabel": xlabel,
            "neg": "Negative impact (deterioration)",
            "pos": "Positive impact (improvement)",
            "metric_note": "Metric: mean(A(t)) over horizon",
        }
    # TR default
    refParam = "Asabiye" if baseParam == "A" else "Entropi"
    title = f"Tornado Analizi: Parametrelerin Nihai {refParam} Üzerindeki Etkisi"
    return {
        "title": title + "(Pertürbasyon: ±%{pct})",
        "xlabel": f"Ortalama {refParam} Değişimi",
        "neg": "Negatif Etki (Yıkım)",
        "pos": "Pozitif Etki (İyileşme)",
        "metric_note": "Metrik: zaman ufku boyunca ortalama A(t)",
    }


def param_labels(lang: str = "TR") -> Dict[str, str]:
    lang = lang.upper().strip()
    if lang == "EN":
        return {
            "c4": "Entropic erosion on A (c4)",
            "c3": "Luxury erosion on A (c3)",
            "c20": "Civil damping on entropy (c20)",
            "c8": "Luxury production speed (c8)",
            "c1": "Legitimacy -> Asabiyya feed (c1)",
            "s1": "Knowledge-based entropy damping (s1)",
            #"c1k": "Knowledge -> Asabiyya feed (c1k)",
            # Umran-related / new:
            # "s3": "Complexity burden: +s3*C*S (s3)",
            # "cC5": "Entropy erosion on Umran (cC5)",
            # "cC6": "Luxury erosion on Umran (cC6)",
            # "e2": "Umran -> Economy infra (e2)",
        }
    return {
        "c4": "Entropik Yıkımın A üzerindeki baskısı (c4)",
        "c3": "Lüksün A üzerindeki yıkıcı etkisi (c3)",
        "c20": "Sivil sönümleme (entropi freni) (c20)",
        "c8": "Lüks üretim hızı (c8)",
        "c1": "Meşruiyet -> Asabiyye beslemesi (c1)",
        "s1": "İlmin entropi sönümlemesi (s1)",
        #"c1k": "İlim -> Asabiyye beslemesi (c1k)",
        # Umran-related / new:
        # "s3": "Karmaşıklık yükü: +s3*C*S (s3)",
        # "cC5": "Entropinin Umran’ı aşındırması (cC5)",
        # "cC6": "Lüksün Umran’ı aşındırması (cC6)",
        # "e2": "Umran -> Ekonomi altyapı etkisi (e2)",
    }


# ------------------------------------------------------------
# 3) Metric (feel free to change)
# ------------------------------------------------------------
def metric_mean_asabiyya(t: np.ndarray, X: np.ndarray) -> float:
    # X columns: [A,E,L,M,S,K,T,C]
    A = X[:, 0]
    return float(np.mean(A))

# ------------------------------------------------------------
# 3) Metric (feel free to change)
# ------------------------------------------------------------
def metric_mean_entropy(t: np.ndarray, X: np.ndarray) -> float:
    # X columns: [A,E,L,M,S,K,T,C]
    S = X[:, 4]
    return float(np.mean(S))


# ------------------------------------------------------------
# 4) Tornado computation
# ------------------------------------------------------------
def set_param(p_obj, key: str, new_val: float):
    # dataclass fields on ModelParams
    if not hasattr(p_obj, key):
        raise AttributeError(f"ModelParams has no field named '{key}'")
    setattr(p_obj, key, float(new_val))


def tornado_analysis(
    engine,
    params_base,
    control_func,
    x0: np.ndarray,
    T_end: float = 200.0,
    num_points: int = 1001,
    perturbation: float = 0.40,
    params_to_test: List[str] = None,
    metric_func: Callable[[np.ndarray, np.ndarray], float] = metric_mean_entropy,
) -> Tuple[float, List[Dict]]:
    """
    Args:
        param_sweep_settings: Optional dict mapping param name to (min_factor, max_factor, num_sweep_points).
            If not provided, falls back to old behavior (±perturbation).
    Returns:
      base_metric, rows
      rows[i] = {key, low, high, range} where values are means over the sweep.
    """
    if params_to_test is None:
        #params_to_test = ["c4", "c3", "c20", "c8", "c1", "s1", "s3", "cC5", "cC6", "e2", "c1k"]
        params_to_test = ["c4", "c3", "c20", "c8", "c1", "s1"]
    
    # Baseline
    #t0, X0, _U0 = engine.simulate_haldun_extended(
    t0, X0, _U0 = simulate_haldun_extended(
        T_end=T_end,
        params=params_base,
        control_func=control_func,
        x0=x0,
        num_points=num_points,
    )
    base_val = metric_func(t0, X0)

    rows = []
    for key in params_to_test:
        base_value = getattr(params_base, key)

        # Low (-perturb)
        p_low = copy.deepcopy(params_base)
        set_param(p_low, key, base_value * (1.0 - perturbation))
        tL, XL, _ = simulate_haldun_extended(
            T_end=T_end, params=p_low, control_func=control_func, x0=x0, num_points=num_points
        )
        val_low = metric_func(tL, XL)
        change_low = val_low - base_val

        # High (+perturb)
        p_high = copy.deepcopy(params_base)
        set_param(p_high, key, base_value * (1.0 + perturbation))
        tH, XH, _ = simulate_haldun_extended(
            T_end=T_end, params=p_high, control_func=control_func, x0=x0, num_points=num_points
        )
        val_high = metric_func(tH, XH)
        change_high = val_high - base_val

        impact_range = abs(change_high - change_low)

        rows.append(
            {
                "key": key,
                "low": float(change_low),
                "high": float(change_high),
                "range": float(impact_range),
            }
        )

    rows.sort(key=lambda r: r["range"], reverse=True)
    return base_val, rows


# ------------------------------------------------------------
# 5) Plot tornado (style similar to your example)
# ------------------------------------------------------------
def plot_tornado(
    rows: List[Dict],
    lang: str = "TR",
    analysisType: str = "A", # can be 'A' for Asabiyyah or 'S' for Entropy
    perturbation: float = 0.40,
    out_png: str = None,
    figsize=(12.5, 6.2),
):
    L = get_labels(lang, baseParam=analysisType)
    PL = param_labels(lang)

    # Fonts (fallback-safe)
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]

    font_title = FontProperties(family="Times New Roman", size=14, weight="bold")
    font_axis = FontProperties(family="Times New Roman", size=11)
    font_tick = FontProperties(family="Times New Roman", size=11, weight="bold")

    labels = [PL.get(r["key"], r["key"]) for r in rows]
    lows = [r["low"] for r in rows]
    highs = [r["high"] for r in rows]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=figsize)

    # Plot each param as two overlayed bars (low, high)
    for i in range(len(labels)):
        # Color by sign (improvement vs deterioration)
        col_low = "#2ca02c" if lows[i] > 0 else "#d62728"
        col_high = "#2ca02c" if highs[i] > 0 else "#d62728"

        ax.barh(i, lows[i], height=0.62, color=col_low, alpha=0.55)
        ax.barh(i, highs[i], height=0.62, color=col_high, alpha=0.85)

        # Numeric annotations near bar ends
        ha_low = "right" if lows[i] < 0 else "left"
        ha_high = "left" if highs[i] > 0 else "right"
        ax.text(lows[i], i, f"{lows[i]:+.3f}", va="center", ha=ha_low, fontsize=10, fontweight="bold")
        ax.text(highs[i], i, f"{highs[i]:+.3f}", va="center", ha=ha_high, fontsize=10, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontproperties=font_tick)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.9)

    pct = int(round(perturbation * 100))
    ax.set_xlabel(L["xlabel"], fontproperties=font_axis, fontweight="bold")
    ax.set_title(L["title"].format(pct=pct), fontproperties=font_title, fontweight="bold")

    # Legend (manual, as in your example)
    from matplotlib.lines import Line2D

    custom = [
        Line2D([0], [0], color="#d62728", lw=5, alpha=0.75),
        Line2D([0], [0], color="#2ca02c", lw=5, alpha=0.75),
    ]
    ax.legend(custom, [L["neg"], L["pos"]], loc="lower right")

    ax.grid(axis="x", alpha=0.32)
    ax.grid(axis="y", alpha=0.32)
    fig.tight_layout()

    if out_png:
        fig.savefig(out_png, dpi=220)
        plt.close(fig)
    else:
        plt.show()


# ------------------------------------------------------------
# 6) End-to-end runner (bilingual, parameterized)
# ------------------------------------------------------------
def run_tornado_umran(
    engine_path: str = "KhaldunianModel/engine/SimulationEngine_ADASImproved.py",
    metric_func: Callable[[np.ndarray, np.ndarray], float] = metric_mean_entropy,
    lang: str = "TR",
    analysisType: str = "A", # can be 'A' for Asabiyyah or 'S' for Entropy
    perturbation: float = 0.40,
    T_end: float = 200.0,
    num_points: int = 1001,
    out_png: str = "tornado_umran.png",
    
):
    #engine = load_engine(engine_path)

    # Baseline params from your engine defaults (edit if you wish)
    #p_base = engine.ModelParams()
    p_base = ModelParams()
    baseline_control = control_scenario_baseline
    # Use a low-reform baseline to mimic your earlier tornado
    # def baseline_control(t, x, p):
    #     return engine.control_scenario_baseline(t, x, p)

    # Initial condition must be 8D now: [A,E,L,M,S,K,T,C]
    x0 = np.array([0.70, 0.50, 0.10, 0.70, 0.20, 0.50, 0.20, 0.45], dtype=float)

    # Parameters to test (includes Umran-related)
    params_to_test = ["c4", "c3", "c20", "c8", "c1", "s1"] # reduced set for clarity
    #params_to_test = ["c4", "c3", "c20", "c8", "c1", "s1", "s3", "cC5", "cC6", "e2", "c1k"] # added c1k (knowledge -> asabiyyah) to the tornado

    base_metric, rows = tornado_analysis(
        engine=None,
        params_base=p_base,
        control_func=baseline_control,
        x0=x0,
        T_end=T_end,
        num_points=num_points,
        perturbation=perturbation,
        params_to_test=params_to_test,
        metric_func=metric_func,
    )

    # Plot
    plot_tornado(rows, lang=lang, perturbation=perturbation, analysisType=analysisType, out_png=out_png)

    # Print a compact table
    print(f"[{lang}] Baseline metric mean(A) = {base_metric:.4f}")
    print("rank | param | lowΔ | highΔ | range")
    for i, r in enumerate(rows, 1):
        print(f"{i:>4} | {r['key']:<5} | {r['low']:+.4f} | {r['high']:+.4f} | {r['range']:.4f}")

    return rows


if __name__ == "__main__":
    # Example usage:
    #   python tornado_umran_C.py
    # or switch language:
    #   run_tornado_umran(lang="EN", out_png="tornado_umran_EN.png")
    engine_path = "KhaldunianModel/engine/SimulationEngine_ADASImproved.py"
    run_tornado_umran(metric_func = metric_mean_asabiyya, engine_path = engine_path, analysisType="A", perturbation = 0.5, lang="TR", out_png="tornado_umran_TR.png")
    #run_tornado_umran(lang="EN", out_png="tornado_umran_EN.png")
    run_tornado_umran(metric_func = metric_mean_asabiyya, engine_path = engine_path, analysisType="A", perturbation = 0.5, lang="EN", out_png=None)

    run_tornado_umran(metric_func = metric_mean_entropy, engine_path = engine_path, analysisType="S", perturbation = 0.5, lang="EN", out_png=None)
