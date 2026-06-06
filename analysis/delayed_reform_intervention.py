"""
Delayed reactive vs preventive reform analysis for the post-SAM Umran model.

Main idea
---------
1. A passive/no-intervention trajectory is simulated first.
2. The time at which social entropy S crosses a critical threshold is estimated.
3. A delayed reactive policy is activated after that crossing plus a response lag.
4. A preventive policy uses lower-intensity double-sigmoid controls earlier.
5. The plot compares entropy trajectories and reform effort costs.

The reform inputs are smooth double-sigmoid profiles:
    u_i(t) = u_i0 + alpha_i^+ sigma(k_i^+ (t - tau_i^+))
                  - alpha_i^- sigma(k_i^- (t - tau_i^-))

where alpha_i^+ > alpha_i^- can leave a post-crisis "new normal" above baseline.

Usage examples
--------------
python delayed_reform_intervention_postSAM_Umran_v2.py --save_fig --show_fig
python delayed_reform_intervention_postSAM_Umran_v2.py --show_fig
python delayed_reform_intervention_postSAM_Umran_v2.py --out_dir results --T_end 140 --save_fig

Version-2 updates
-----------------
- Figure saving is optional; the default is no figure file unless --save_fig is used.
- The upper panel now shades two distinct areas:
  (i) prevented collapse / avoided entropy burden relative to the passive path;
  (ii) delayed-response excess entropy burden between the delayed reactive path and
       the preventive path.
- The preventive entropy trajectory is explicitly shown in the legend as a dash-dot
  blue line.
  
  This code is generated with the help of GPTv5.5 Pro and is modified, 
  adapted and tailored to implement the required functionality 
  It is intended to serve for educational and illustrative purposes.
"""

from __future__ import annotations

__author__ = "M. Nedim ALPDEMİR"
__copyright__ = "Copyright (C) 2026 M. Nedim ALPDEMİR"
__license__ = "GNU General Public License"
__version__ = "1.0.0"
__status__ = "development"
__date__ = "02/04/2026"
__deprecated__ = False

import argparse
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
import sys
from typing import Callable, Dict, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.SimulationEngine_ADASImproved import (
    simulate_haldun_extended,
    ModelParams,
)

IDX = {"A": 0, "E": 1, "L": 2, "M": 3, "S": 4, "K": 5, "T": 6, "C": 7}
STATE_NAMES = ["A", "E", "L", "M", "S", "K", "T", "C"]


def sigmoid(t: np.ndarray | float, tau: float, k: float) -> np.ndarray | float:
    """Numerically stable logistic transition."""
    z = np.clip(k * (np.asarray(t) - tau), -60, 60)
    return 1.0 / (1.0 + np.exp(-z))


def double_sigmoid(t: np.ndarray | float, base: float, rise_amp: float, fall_amp: float,
                   tau_rise: float, tau_fall: float, k_rise: float, k_fall: float,
                   clip: bool = True) -> np.ndarray | float:
    """Smooth mobilization-plateau-demobilization profile."""
    u = base + rise_amp * sigmoid(t, tau_rise, k_rise) - fall_amp * sigmoid(t, tau_fall, k_fall)
    if clip:
        u = np.clip(u, 0.0, 1.0)
    return u


def make_double_sigmoid_control(config: Dict[str, float]) -> Callable[[float, np.ndarray, ModelParams], Tuple[float, float]]:
    """Return a control function compatible with simulate_haldun_extended."""

    def control(t: float, x: np.ndarray, p: ModelParams) -> Tuple[float, float]:
        uG = double_sigmoid(
            t,
            base=config["uG_base"],
            rise_amp=config["uG_rise_amp"],
            fall_amp=config["uG_fall_amp"],
            tau_rise=config["uG_tau_rise"],
            tau_fall=config["uG_tau_fall"],
            k_rise=config["uG_k_rise"],
            k_fall=config["uG_k_fall"],
        )
        uC = double_sigmoid(
            t,
            base=config["uC_base"],
            rise_amp=config["uC_rise_amp"],
            fall_amp=config["uC_fall_amp"],
            tau_rise=config["uC_tau_rise"],
            tau_fall=config["uC_tau_fall"],
            k_rise=config["uC_k_rise"],
            k_fall=config["uC_k_fall"],
        )
        return float(uG), float(uC)

    return control


def make_constant_control(uG: float, uC: float) -> Callable[[float, np.ndarray, ModelParams], Tuple[float, float]]:
    def control(t: float, x: np.ndarray, p: ModelParams) -> Tuple[float, float]:
        return float(uG), float(uC)
    return control


def make_params(stress_preset: bool = True) -> ModelParams:
    """Construct parameters. Optional stress preset makes the delayed-intervention regime visible."""
    p = ModelParams()
    if not stress_preset:
        return p

    # The values below are conservative multipliers, applied only if attributes exist.
    # They create an adverse operating regime in which delayed intervention matters.
    multipliers = {
        # # stronger erosion and entropy sources
        # "c3": 1.15, "c4": 1.20, "c8": 1.15, "c14": 1.20,
        # "c15": 1.15, "c16": 1.10, "s2": 1.15, "s3": 1.10,
        # # slightly weaker natural damping, not knowledge damping
        # "c17": 0.90,
        # # make top-down/civil channels visible but not overwhelming
        # "c11G": 1.05, "c11C": 1.05, "c20": 1.00,
        # "k5": 1.10, "k6": 1.10, "t4": 1.05, "t5": 1.05,
        
        # stronger erosion and entropy sources
        # "c3": 1.15, "c4": 1.20, "c8": 1.15, "c14": 1.20,
        # "c15": 1.15, "c16": 1.10, "s2": 1.15, "s3": 1.10,
        
        "c3": 0.55, "c4": 0.60, "c8": 0.65, "c14": 0.60,
        "c15": 0.65, "c16": 0.70, "s2": 0.6, "s3": 0.65,
        
        # slightly weaker natural damping, not knowledge damping
        #"c17": 0.90,
        "c17": 0.70,
        # make top-down/civil channels visible but not overwhelming
        # "c11G": 1.05, "c11C": 1.05, "c20": 1.00,
        # "k5": 1.10, "k6": 1.10, "t4": 1.05, "t5": 1.05,
        "c11G": 0.85, "c11C": 0.85, "c20": 0.80,
        "k5": 0.90, "k6": 0.90, "t4": 0.85, "t5": 0.85,
    }
    for name, mult in multipliers.items():
        if hasattr(p, name):
            setattr(p, name, float(getattr(p, name)) * mult)
    return p


def simulate_case(control_func: Callable, params: ModelParams, x0: np.ndarray,
                  T_end: float, num_points: int):
    t, X, U = simulate_haldun_extended(
        T_end=T_end,
        params=params,
        control_func=control_func,
        x0=x0,
        num_points=num_points,
    )
    # Some older engines may not return U correctly; reconstruct if needed.
    if U is None or np.asarray(U).ndim != 2 or np.asarray(U).shape[1] < 2:
        U = np.array([control_func(float(ti), Xi, params) for ti, Xi in zip(t, X)], dtype=float)
    return np.asarray(t), np.asarray(X), np.asarray(U)


def first_crossing_time(t: np.ndarray, y: np.ndarray, threshold: float) -> float | None:
    idx = np.where(y >= threshold)[0]
    return float(t[idx[0]]) if len(idx) else None


def build_policy_configs(t_cross: float, args) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Create delayed reactive and preventive double-sigmoid policy configurations."""
    reactive_start = float(t_cross + args.response_delay)
    preventive_start = max(0.0, float(t_cross - args.preventive_lead))

    # Delayed reactive policy: stronger, later, and more persistent.
    reactive = {
        "uG_base": args.uG_base,
        "uC_base": args.uC_base,
        "uG_rise_amp": args.reactive_uG_rise,
        "uG_fall_amp": args.reactive_uG_fall,
        "uG_tau_rise": reactive_start,
        "uG_tau_fall": reactive_start + args.reactive_uG_duration,
        "uG_k_rise": args.reactive_uG_k_rise,
        "uG_k_fall": args.reactive_uG_k_fall,
        "uC_rise_amp": args.reactive_uC_rise,
        "uC_fall_amp": args.reactive_uC_fall,
        "uC_tau_rise": reactive_start + args.reactive_uC_lag,
        "uC_tau_fall": reactive_start + args.reactive_uC_lag + args.reactive_uC_duration,
        "uC_k_rise": args.reactive_uC_k_rise,
        "uC_k_fall": args.reactive_uC_k_fall,
        "uC_base": args.uC_base,
    }

    # Preventive policy: earlier, lower amplitude, smoother, lower long-run burden.
    preventive = {
        "uG_base": args.uG_base,
        "uC_base": args.uC_base,
        "uG_rise_amp": args.preventive_uG_rise,
        "uG_fall_amp": args.preventive_uG_fall,
        "uG_tau_rise": preventive_start,
        "uG_tau_fall": preventive_start + args.preventive_uG_duration,
        "uG_k_rise": args.preventive_uG_k_rise,
        "uG_k_fall": args.preventive_uG_k_fall,
        "uC_rise_amp": args.preventive_uC_rise,
        "uC_fall_amp": args.preventive_uC_fall,
        "uC_tau_rise": preventive_start + args.preventive_uC_lag,
        "uC_tau_fall": preventive_start + args.preventive_uC_lag + args.preventive_uC_duration,
        "uC_k_rise": args.preventive_uC_k_rise,
        "uC_k_fall": args.preventive_uC_k_fall,
    }
    return reactive, preventive


def effort_metrics(t: np.ndarray, X: np.ndarray, U: np.ndarray, S_crit: float, S_chaos: float) -> Dict[str, float]:
    A, S, C = X[:, IDX["A"]], X[:, IDX["S"]], X[:, IDX["C"]]
    total_effort = U[:, 0] + U[:, 1]
    Tspan = float(t[-1] - t[0]) if len(t) > 1 else 1.0
    tail_start = t[0] + 0.75 * Tspan
    tail_idx = t >= tail_start
    return {
        "A_final": float(A[-1]),
        "S_final": float(S[-1]),
        "C_final": float(C[-1]),
        "S_peak": float(np.max(S)),
        "S_mean": float(np.trapz(S, t) / Tspan),
        "effort_mean": float(np.trapz(total_effort, t) / Tspan),
        "effort_tail_mean": float(np.mean(total_effort[tail_idx])) if np.any(tail_idx) else float(total_effort[-1]),
        "high_risk_exposure": float(np.trapz(np.maximum(S - S_crit, 0.0), t) / Tspan),
        "chaos_exposure": float(np.trapz(np.maximum(S - S_chaos, 0.0), t) / Tspan),
    }




def pairwise_comparison_metrics(results: Dict[str, Any], args) -> Dict[str, float]:
    """Quantify the two shaded regions and effort differences in the upper panel.

    The first term measures the entropy burden prevented by the delayed reactive
    intervention relative to the passive trajectory. The second measures the
    additional entropy exposure caused by waiting for reactive intervention rather
    than acting preventively. Both are normalized by the simulation horizon.
    """
    t = results["passive"]["t"]
    Tspan = float(t[-1] - t[0]) if len(t) > 1 else 1.0

    S_pass = results["passive"]["X"][:, IDX["S"]]
    S_reac = results["reactive"]["X"][:, IDX["S"]]
    S_prev = results["preventive"]["X"][:, IDX["S"]]

    U_reac = results["reactive"]["U"]
    U_prev = results["preventive"]["U"]
    effort_reac = U_reac[:, 0] + U_reac[:, 1]
    effort_prev = U_prev[:, 0] + U_prev[:, 1]

    return {
        "prevented_entropy_burden_passive_minus_reactive": float(np.trapz(np.maximum(S_pass - S_reac, 0.0), t) / Tspan),
        "delayed_response_excess_entropy_reactive_minus_preventive": float(np.trapz(np.maximum(S_reac - S_prev, 0.0), t) / Tspan),
        "reactive_minus_preventive_mean_effort": float(np.trapz(effort_reac - effort_prev, t) / Tspan),
        "reactive_minus_preventive_tail_effort": float(np.mean((effort_reac - effort_prev)[t >= t[0] + 0.75 * Tspan])),
        "reactive_minus_preventive_peak_entropy": float(np.max(S_reac) - np.max(S_prev)),
        "reactive_minus_preventive_final_entropy": float(S_reac[-1] - S_prev[-1]),
    }


def create_plot(results: Dict[str, Any], metrics: pd.DataFrame, args, out_path: str | None = None,
                show_fig: bool = False):
    t = results["passive"]["t"]
    fig = plt.figure(figsize=(14.5, 12.2), dpi=args.dpi)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], width_ratios=[1.15, 0.85], hspace=0.30, wspace=0.24)

    ax = fig.add_subplot(gs[0, :])
    ax2 = ax.twinx()

    # Background zones for entropy.
    ax.axhspan(0, args.S_crit, color="#dff0d8", alpha=0.55, zorder=0)
    ax.axhspan(args.S_crit, args.S_chaos, color="#fff3cd", alpha=0.55, zorder=0)
    ax.axhspan(args.S_chaos, 1.0, color="#f8d7da", alpha=0.55, zorder=0)
    ax.text(5.0, 0.10, "SAFE ZONE", fontsize=10, weight="bold", color="#4c956c")
    ax.text(-3.1, args.S_crit + 0.03, "CRITICAL RISK ZONE", fontsize=10, weight="bold", color="#b7791f")
    ax.text(-3.1, args.S_chaos + 0.21, "CHAOS ZONE", fontsize=10, weight="bold", color="#b94a48")

    # Entropy trajectories.  The preventive trajectory is deliberately
    # dash-dotted and explicitly labeled, because the gap between the delayed
    # reactive curve and the preventive curve is one of the main messages.
    colors = {"passive": "red", "reactive": "green", "preventive": "#5e3705"}
    S_pass = results["passive"]["X"][:, IDX["S"]]
    S_reac = results["reactive"]["X"][:, IDX["S"]]
    S_prev = results["preventive"]["X"][:, IDX["S"]]

    h_pass, = ax.plot(t, S_pass, "--", lw=2.2, color=colors["passive"], label="No intervention / passive")
    h_reac, = ax.plot(t, S_reac, "-",  lw=2.8, color=colors["reactive"], label="Delayed reactive intervention")
    h_prev, = ax.plot(t, S_prev, "-.", lw=2.8, color=colors["preventive"], label="Early preventive intervention")

    # Region 1: prevented collapse / avoided entropy burden relative to passive.
    ax.fill_between(
        t, S_reac, S_pass,
        where=S_pass >= S_reac,
        interpolate=True,
        color="gray", alpha=0.16, hatch="//", zorder=1,
        label="Prevented entropy burden vs passive",
    )

    # Region 2: the excess entropy exposure caused by waiting until the
    # delayed-reactive activation instead of acting preventively.
    delay_mask = S_reac >= S_prev
    ax.fill_between(
        t, S_prev, S_reac,
        where=delay_mask,
        interpolate=True,
        color="#fdae6b", alpha=0.30, hatch="xx", zorder=2,
        label="Excess burden from delayed response",
    )

    if np.any(delay_mask):
        mid_idx = np.where(delay_mask)[0][len(np.where(delay_mask)[0]) // 2]
        ax.text(min(t[mid_idx] + 19, t[-1] - 16), min(S_reac[mid_idx] + 0.12, 0.93), "Excess entropy\nfrom delay", fontsize=10,  color="#995f09")
        # ax.annotate(
        #     "Excess entropy\nfrom delay",
        #     xy=(t[mid_idx]+4, 0.51 * (S_reac[mid_idx] + S_prev[mid_idx])),
        #     xytext=(min(t[mid_idx] + 19, t[-1] - 16), min(S_reac[mid_idx] + 0.12, 0.93)),
        #     arrowprops=dict(arrowstyle="->", lw=1.1, color="#b35806"),
        #     fontsize=11, color="#5f3f04",
        # )

    # Intervention effort on secondary axis.
    U_reac = results["reactive"]["U"]
    U_prev = results["preventive"]["U"]
    effort_reac = U_reac[:, 0] + U_reac[:, 1]
    effort_prev = U_prev[:, 0] + U_prev[:, 1]
    #ax2.fill_between(t, 0, effort_reac, color="#9ecae1", alpha=0.22, label="Reactive reform effort")
    ax2.plot(t, effort_reac, color="#092E7E", lw=1.8, alpha=0.95, label="Reactive effort profile")
    ax2.plot(t, effort_prev, color="#6baed6", lw=1.8, ls="--", alpha=0.95, label="Preventive reform effort")

    ax.axhline(args.S_crit, color="black", lw=1.0, ls=":", alpha=0.6)
    ax.axhline(args.S_chaos, color="darkred", lw=1.0, ls=":", alpha=0.35)
    ax.axvline(results["t_cross"], color="black", lw=1.1, ls="--", alpha=0.7)
    ax.axvline(results["reactive_start"], color="green", lw=1.1, ls="--", alpha=0.7)
    ax.axvline(results["preventive_start"], color="#1f77b4", lw=1.1, ls="--", alpha=0.7)

    ax.annotate("Entropy threshold\ncrossing", xy=(results["t_cross"], args.S_crit), xytext=(results["t_cross"] + 3, args.S_crit + 0.14),
                arrowprops=dict(arrowstyle="->", lw=1.2), fontsize=9)
    ax.annotate("Delayed intervention\nactivation", xy=(results["reactive_start"], np.interp(results["reactive_start"], t, S_reac)),
                xytext=(results["reactive_start"] + 4, 0.82), arrowprops=dict(arrowstyle="->", lw=1.2, color="green"), fontsize=9, color="green")
    ax.annotate("Preventive activation", xy=(results["preventive_start"], np.interp(results["preventive_start"], t, S_prev)),
                xytext=(results["preventive_start"] + 4, 0.22), arrowprops=dict(arrowstyle="->", lw=1.2, color="#1f77b4"), fontsize=9, color="#1f77b4")

    ax.set_title("The Impact of Delayed Reactive vs Preventive Reform", fontsize=14, weight="bold")
    ax.set_xlabel("Time (t)")
    ax.set_ylabel("Social entropy S(t)")
    ax.set_ylim(0, 1.0)
    ax2.set_ylabel("Total reform effort  u_G(t)+u_C(t)", color="#2171b5", weight="bold")
    ax2.set_ylim(0, max(1.1, 1.1 * float(np.max(effort_reac))))
    ax.grid(True, alpha=0.25)

    # Combined legend.
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    # Remove duplicate effort labels from the combined legend while preserving trajectory labels.
    combined = []
    seen = set()
    for handle, label in zip(lines1 + lines2, labels1 + labels2):
        if label not in seen:
            combined.append((handle, label))
            seen.add(label)
    ax.legend([h for h, _ in combined], [l for _, l in combined], loc="lower right", framealpha=0.90, fontsize=9.0)

    # Bottom-left: separate control channels.
    axc = fig.add_subplot(gs[1, 0])
    axc.plot(t, U_reac[:, 0], color="black", lw=2.3, label="Reactive $u_G$")
    axc.plot(t, U_reac[:, 1], color="firebrick", lw=2.3, label="Reactive $u_C$")
    axc.plot(t, U_prev[:, 0], color="black", lw=1.8, ls="--", alpha=0.65, label="Preventive $u_G$")
    axc.plot(t, U_prev[:, 1], color="firebrick", lw=1.8, ls="--", alpha=0.65, label="Preventive $u_C$")
    axc.set_title("Double-Sigmoid Reform Input Profiles", fontsize=12, weight="bold")
    axc.set_xlabel("Time (t)")
    axc.set_ylabel("Input intensity")
    axc.set_ylim(0, 1.05)
    axc.grid(True, alpha=0.25)
    axc.legend(loc="best", ncol=2, fontsize=8)

    # Bottom-right: cost/outcome summary.
    axb = fig.add_subplot(gs[1, 1])
    metric_cols = ["S_peak", "S_final", "high_risk_exposure", "effort_mean", "effort_tail_mean", "A_final", "C_final"]
    display_names = ["Peak S", "Final S", "Risk\nexposure", "Mean\neffort", "Tail\neffort", "Final A", "Final C"]
    m = metrics.set_index("scenario")
    x = np.arange(len(metric_cols))
    width = 0.25
    scenarios = ["passive", "reactive", "preventive"]
    bar_colors = ["red", "green", "#1f77b4"]
    for i, sc in enumerate(scenarios):
        vals = [m.loc[sc, c] for c in metric_cols]
        axb.bar(x + (i - 1) * width, vals, width=width, label=sc.capitalize(), color=bar_colors[i], alpha=0.72)
    axb.set_xticks(x)
    axb.set_xticklabels(display_names, fontsize=8)
    axb.set_ylim(0, max(1.05, 1.1 * float(metrics[metric_cols].to_numpy().max())))
    axb.set_title("Outcome and Sustainability Cost", fontsize=12, weight="bold")
    axb.grid(True, axis="y", alpha=0.25)
    axb.legend(fontsize=8)

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    if show_fig:
        plt.show()
    else:
        plt.close(fig)


def run_analysis(args):
    os.makedirs(args.out_dir, exist_ok=True)
    params = make_params(stress_preset=not args.no_stress_preset)
    x0 = np.array(args.x0, dtype=float)
    if x0.size != 8:
        raise ValueError("x0 must have 8 entries: [A,E,L,M,S,K,T,C].")

    passive_control = make_constant_control(args.uG_base, args.uC_base)
    t_pass, X_pass, U_pass = simulate_case(passive_control, params, x0, args.T_end, args.num_points)
    t_cross = first_crossing_time(t_pass, X_pass[:, IDX["S"]], args.S_crit)
    if t_cross is None:
        # Use the time of maximum S as fallback.
        t_cross = float(t_pass[int(np.argmax(X_pass[:, IDX["S"]]))])
        print(f"WARNING: Passive scenario did not cross S_crit={args.S_crit:.3f}; using max-S time t={t_cross:.3f} as fallback.")

    reactive_cfg, preventive_cfg = build_policy_configs(t_cross, args)
    reactive_control = make_double_sigmoid_control(reactive_cfg)
    preventive_control = make_double_sigmoid_control(preventive_cfg)

    t_reac, X_reac, U_reac = simulate_case(reactive_control, params, x0, args.T_end, args.num_points)
    t_prev, X_prev, U_prev = simulate_case(preventive_control, params, x0, args.T_end, args.num_points)

    results = {
        "passive": {"t": t_pass, "X": X_pass, "U": U_pass},
        "reactive": {"t": t_reac, "X": X_reac, "U": U_reac},
        "preventive": {"t": t_prev, "X": X_prev, "U": U_prev},
        "t_cross": float(t_cross),
        "reactive_start": float(t_cross + args.response_delay),
        "preventive_start": max(0.0, float(t_cross - args.preventive_lead)),
        "reactive_cfg": reactive_cfg,
        "preventive_cfg": preventive_cfg,
    }

    rows = []
    for name, r in [("passive", results["passive"]), ("reactive", results["reactive"]), ("preventive", results["preventive"] )]:
        met = effort_metrics(r["t"], r["X"], r["U"], args.S_crit, args.S_chaos)
        met["scenario"] = name
        rows.append(met)
    metrics = pd.DataFrame(rows)

    # Add a compact comparison table relative to reactive.
    metrics_path = os.path.join(args.out_dir, "delayed_reform_postSAM_Umran_metrics.csv")
    metrics.to_csv(metrics_path, index=False)

    cfg_path = os.path.join(args.out_dir, "delayed_reform_postSAM_Umran_policy_configs.csv")
    cfg_df = pd.DataFrame([
        {"scenario": "reactive", **reactive_cfg},
        {"scenario": "preventive", **preventive_cfg},
    ])
    cfg_df.to_csv(cfg_path, index=False)

    pairwise = pairwise_comparison_metrics(results, args)
    pairwise_path = os.path.join(args.out_dir, "delayed_reform_postSAM_Umran_pairwise_comparison.csv")
    pd.DataFrame([pairwise]).to_csv(pairwise_path, index=False)

    fig_path = None
    if args.save_fig:
        fig_path = os.path.join(args.out_dir, args.figure_name)
    create_plot(results, metrics, args, out_path=fig_path, show_fig=args.show_fig)

    print("Analysis complete.")
    print(f"Entropy threshold reference time: t_cross={t_cross:.3f}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Policy config saved to: {cfg_path}")
    print(f"Pairwise comparison metrics saved to: {pairwise_path}")
    if fig_path:
        print(f"Figure saved to: {fig_path}")
    return results, metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Delayed reactive vs preventive reform analysis for the post-SAM Umran model.")
    parser.add_argument("--out_dir", default="delayed_reform_postSAM_Umran_out")
    parser.add_argument("--figure_name", default="Delayed_Reform_Intervention_PostSAM_Umran_v2.png")
    parser.add_argument("--save_fig", dest="save_fig", action="store_true", default=True,
                        help="Save the generated figure. Default: do not save.")
    parser.add_argument("--no_save_fig", dest="save_fig", action="store_false",
                        help="Do not save the generated figure.")
    parser.add_argument("--show_fig", action="store_true", default=False, help="Display the figure interactively. Default: show the figure.")
    parser.add_argument("--dpi", type=int, default=360)

    parser.add_argument("--T_end", type=float, default=120.0)
    parser.add_argument("--num_points", type=int, default=1001)
    parser.add_argument("--x0", type=float, nargs=8, default=[0.70, 0.50, 0.22, 0.65, 0.20, 0.45, 0.25, 0.25],
                        help="Initial state [A,E,L,M,S,K,T,C].")
    parser.add_argument("--no_stress_preset", action="store_true", help="Disable adverse-conditions parameter multipliers.")

    # Zone thresholds.
    parser.add_argument("--S_crit", type=float, default=0.45)
    parser.add_argument("--S_chaos", type=float, default=0.70)

    # Baseline reform effort.
    parser.add_argument("--uG_base", type=float, default=0.05)
    parser.add_argument("--uC_base", type=float, default=0.05)

    # Timing.
    parser.add_argument("--response_delay", type=float, default=10.0, help="Delay after passive S crosses S_crit before reactive intervention starts.")
    parser.add_argument("--preventive_lead", type=float, default=24.0, help="How many time units before crossing the preventive intervention begins.")

    # # Reactive double-sigmoid policy defaults.
    # parser.add_argument("--reactive_uG_rise", type=float, default=0.82)
    # parser.add_argument("--reactive_uG_fall", type=float, default=0.30)
    # parser.add_argument("--reactive_uG_duration", type=float, default=62.0)
    # parser.add_argument("--reactive_uG_k_rise", type=float, default=0.28)
    # parser.add_argument("--reactive_uG_k_fall", type=float, default=0.11)

    # parser.add_argument("--reactive_uC_lag", type=float, default=14.0)
    # parser.add_argument("--reactive_uC_rise", type=float, default=0.72)
    # parser.add_argument("--reactive_uC_fall", type=float, default=0.22)
    # parser.add_argument("--reactive_uC_duration", type=float, default=76.0)
    # parser.add_argument("--reactive_uC_k_rise", type=float, default=0.22)
    # parser.add_argument("--reactive_uC_k_fall", type=float, default=0.10)

    # # Preventive double-sigmoid policy defaults.
    # parser.add_argument("--preventive_uG_rise", type=float, default=0.50)
    # parser.add_argument("--preventive_uG_fall", type=float, default=0.28)
    # parser.add_argument("--preventive_uG_duration", type=float, default=66.0)
    # parser.add_argument("--preventive_uG_k_rise", type=float, default=0.16)
    # parser.add_argument("--preventive_uG_k_fall", type=float, default=0.08)

    # parser.add_argument("--preventive_uC_lag", type=float, default=8.0)
    # parser.add_argument("--preventive_uC_rise", type=float, default=0.44)
    # parser.add_argument("--preventive_uC_fall", type=float, default=0.22)
    # parser.add_argument("--preventive_uC_duration", type=float, default=82.0)
    # parser.add_argument("--preventive_uC_k_rise", type=float, default=0.14)
    # parser.add_argument("--preventive_uC_k_fall", type=float, default=0.08)
    parser.add_argument("--reactive_uG_rise", type=float, default=0.78)
    parser.add_argument("--reactive_uG_fall", type=float, default=0.56)
    parser.add_argument("--reactive_uG_duration", type=float, default=48.0)
    parser.add_argument("--reactive_uG_k_rise", type=float, default=0.22)
    parser.add_argument("--reactive_uG_k_fall", type=float, default=0.18)

    parser.add_argument("--reactive_uC_lag", type=float, default=12.0)
    parser.add_argument("--reactive_uC_rise", type=float, default=0.68)
    parser.add_argument("--reactive_uC_fall", type=float, default=0.48)
    parser.add_argument("--reactive_uC_duration", type=float, default=56.0)
    parser.add_argument("--reactive_uC_k_rise", type=float, default=0.22)
    parser.add_argument("--reactive_uC_k_fall", type=float, default=0.18)

    # Preventive double-sigmoid policy defaults.
    parser.add_argument("--preventive_uG_rise", type=float, default=0.54)
    parser.add_argument("--preventive_uG_fall", type=float, default=0.22)
    parser.add_argument("--preventive_uG_duration", type=float, default=68.0)
    parser.add_argument("--preventive_uG_k_rise", type=float, default=0.18)
    parser.add_argument("--preventive_uG_k_fall", type=float, default=0.10)

    parser.add_argument("--preventive_uC_lag", type=float, default=20.0)
    parser.add_argument("--preventive_uC_rise", type=float, default=0.56)
    parser.add_argument("--preventive_uC_fall", type=float, default=0.18)
    parser.add_argument("--preventive_uC_duration", type=float, default=79.0)
    parser.add_argument("--preventive_uC_k_rise", type=float, default=0.22)
    parser.add_argument("--preventive_uC_k_fall", type=float, default=0.13)

    return parser.parse_args()


if __name__ == "__main__":
    run_analysis(parse_args())
