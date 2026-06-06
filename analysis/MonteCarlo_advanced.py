from __future__ import annotations
"""
MonteCarlo_advanced.py
-------------------------------------------------
This module implements Monte Carlo threshold-triggered reform analysis for the extended
Khaldunian system dynamics model with Umran / Civilization stock C(t).
Monte carlo simulations are run with randomized model parameters and a threshold-triggered reform scenario,
where the reform intensity is determined by random draws within specified ranges.
The control function also ensures that the total reform intensity does not exceed a specified cap.


State order expected from the local KhaldunianModel engine:
    X = [A, E, L, M, S, K, T, C]
Controls:
    U = [u_G, u_C]

This code is generated with the help of GPTv5.5 Pro and is modified, 
adapted and tailored to implement the required functionality 
It is intended to serve for educational and illustrative purposes.

"""

__author__ = "M. Nedim ALPDEMİR"
__copyright__ = "Copyright (C) 2026 M. Nedim ALPDEMİR"
__license__ = "GNU General Public License"
__version__ = "1.0.0"
__status__ = "development"
__date__ = "02/04/2026"
__deprecated__ = False



from copy import deepcopy
from pathlib import Path
import sys
from typing import Callable, Dict, Iterable, Tuple

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.SimulationEngine_ADASImproved import (
    simulate_haldun_extended,
    ModelParams,
)


# -----------------------------
# State indices
# X = [A, E, L, M, S, K, T, C]
# U = [uG, uC]
# -----------------------------
IDX: Dict[str, int] = {
    "A": 0,
    "E": 1,
    "L": 2,
    "M": 3,
    "S": 4,
    "K": 5,
    "T": 6,
    "C": 7,
}
STATE_ORDER = ["A", "E", "L", "M", "S", "K", "T", "C"]
DEFAULT_C0 = 0.20


LABELS = {
    "EN": {
        "title_spaghetti": "Monte Carlo: Asabiyyah trajectories (success=green, failure=red)",
        "xlabel_time": "Time (t)",
        "ylabel_A": "Asabiyyah (A)",
        "baseline": "Baseline (low reform)",
        "mean_success": "Mean of successful runs",
        "target_A": r"Target $A_{\mathrm{crit}}$",
        "trigger_time": r"Baseline trigger time",
        "title_scatter": "Post-trigger reform intensity vs final Asabiyyah",
        "xlabel_utot": r"Post-trigger intensity $u_G^*+u_C^*$",
        "ylabel_Aend": r"Final $A(T)$",
        "succ": "Successful",
        "fail": "Unsuccessful",
        "title_deltas": "Critical shifts linked to successful recovery (mean ± 95% CI)",
        "ylabel_deltas": "Successful mean − Baseline mean (post-trigger window)",
        "no_success": "No successful runs under current settings.",
        "delta_labels": ["ΔE", "ΔL", "ΔK (ilm)", "ΔT", "ΔM", "ΔC (umran)"],
    },
    "TR": {
        "title_spaghetti": "Monte Carlo: Asabiyye eğrileri (başarılı=yeşil, başarısız=kırmızı)",
        "xlabel_time": "Zaman (t)",
        "ylabel_A": "Asabiyye (A)",
        "baseline": "Baz senaryo (düşük ıslah)",
        "mean_success": "Başarılı koşuların ortalaması",
        "target_A": r"Hedef $A_{\mathrm{crit}}$",
        "trigger_time": r"Baz eşik zamanı",
        "title_scatter": "Eşik sonrası ıslah şiddeti ve nihai asabiyye",
        "xlabel_utot": r"Eşik sonrası şiddet $u_G^*+u_C^*$",
        "ylabel_Aend": r"Nihai $A(T)$",
        "succ": "Başarılı",
        "fail": "Başarısız",
        "title_deltas": "Başarıyla ilişkili kritik farklar (ortalama ± %95 GA)",
        "ylabel_deltas": "Başarılı ort. − Baz ort. (eşik sonrası pencere)",
        "no_success": "Mevcut ayarlarda başarılı koşu yok.",
        "delta_labels": ["ΔE", "ΔL", "ΔK (ilim)", "ΔT", "ΔM", "ΔC (umran)"],
    },
}


def _get_lang(lang: str) -> str:
    lang = (lang or "EN").upper()
    return "TR" if lang.startswith("TR") else "EN"


def ensure_params_instance(params=None):
    """Accept None, a ModelParams instance, or accidentally passed ModelParams class."""
    if params is None:
        return ModelParams()
    if isinstance(params, type):
        return params()
    return params


def coerce_x0(x0, default_c0: float = DEFAULT_C0) -> np.ndarray:
    """Return an 8D state vector. A 7D vector is accepted and C0 is appended."""
    if x0 is None:
        return np.array([0.70, 0.50, 0.30, 0.60, 0.20, 0.50, 0.20, default_c0], dtype=float)
    x0 = np.asarray(x0, dtype=float)
    if x0.shape[0] == 8:
        return x0
    if x0.shape[0] == 7:
        return np.append(x0, float(default_c0))
    raise ValueError(f"x0 must have length 8 for the Umran model, or length 7 for backward-compatible C0 append. Got {x0.shape[0]}.")


def post_trigger_mean(X: np.ndarray, i0: int, tail_frac: float = 1.0) -> np.ndarray:
    """
    Mean state vector over the post-trigger window.

    X: (N,8) for Umran model
    i0: trigger crossing index
    tail_frac: 1.0 => i0..end; 0.5 => only final half of the post-trigger window
    """
    i0 = int(max(0, min(i0, X.shape[0] - 1)))
    j0 = i0
    j1 = X.shape[0]
    if tail_frac < 1.0:
        j0 = int(j0 + (j1 - j0) * (1.0 - tail_frac))
        j0 = max(i0, min(j0, j1 - 1))
    return np.mean(X[j0:j1, :], axis=0)


# =============================
# 1) Parameter perturbation
# =============================
def perturb_model_params(base_params, noise_level: float = 0.20, rng=None, positive_only: bool = True):
    """
    Perturb a ModelParams object by +/- noise_level using a uniform multiplier.

    Fixed bug from older file: the old version assigned the multiplier itself to
    each field. This version correctly assigns value * multiplier.
    """
    if rng is None:
        rng = np.random.default_rng()

    p = deepcopy(ensure_params_instance(base_params))
    for field in vars(p):
        val = getattr(p, field)
        if isinstance(val, (int, float, np.floating)):
            mult = rng.uniform(1.0 - noise_level, 1.0 + noise_level)
            new_val = float(val) * mult
            if positive_only:
                new_val = max(1e-10, new_val)
            setattr(p, field, new_val)
    return p


# =====================================
# 2) Warm-up trigger-time estimate
# =====================================
def estimate_entropy_trigger_time(
    x0,
    base_params,
    S_crit: float = 0.4,
    u_low: Tuple[float, float] = (0.05, 0.05),
    n_warmup: int = 40,
    noise_level: float = 0.20,
    T_end: float = 200.0,
    num_points: int = 1001,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)
    t_cross = []
    x0 = coerce_x0(x0)
    base_params = ensure_params_instance(base_params)

    def control_low(t, x, params):
        return u_low

    for _ in range(n_warmup):
        p_i = perturb_model_params(base_params, noise_level, rng)
        t, X, U = simulate_haldun_extended(
            T_end=T_end,
            params=p_i,
            control_func=control_low,
            x0=x0,
            num_points=num_points,
        )
        S = X[:, IDX["S"]]
        idx = np.where(S >= S_crit)[0]
        t_cross.append(float(t[idx[0]]) if len(idx) else float(T_end))

    return float(np.median(t_cross)), float(np.mean(t_cross)), np.array(t_cross)


# =============================
# 3) Control profiles
# =============================
def sigmoid(t, t0, k: float = 1.0):
    """Logistic S-curve transition."""
    return 1.0 / (1.0 + np.exp(-k * (t - t0)))


def control_scenario_realistic(t, x, p):
    """
    Generic double-sigmoid reform profile: rise -> plateau -> partial relaxation.
    This function is not used directly in the Monte Carlo, but serves as a template for the more complex, 
    randomized realistic_after control mode in make_threshold_random_reform_control.
    So that the Monte Carlo can capture a range of realistic reform profiles, 
    the parameters of this function are randomized per run in make_threshold_random_reform_control 
    when control_mode="realistic_after".
    """
    ug_base, ug_start, ug_end = 0.20, 30.0, 80.0
    ug_rise_amp, ug_fall_amp = 0.60, 0.30
    u_G = ug_base + ug_rise_amp * sigmoid(t, ug_start, k=0.3) - ug_fall_amp * sigmoid(t, ug_end, k=0.2)

    uc_base, uc_start, uc_end = 0.20, 50.0, 100.0
    uc_rise_amp, uc_fall_amp = 0.50, 0.20
    u_C = uc_base + uc_rise_amp * sigmoid(t, uc_start, k=0.25) - uc_fall_amp * sigmoid(t, uc_end, k=0.2)

    return float(np.clip(u_G, 0.0, 1.0)), float(np.clip(u_C, 0.0, 1.0))


def make_threshold_random_reform_control(
    S_crit: float = 0.4,
    u_low: Tuple[float, float] = (0.05, 0.05),
    uG_range: Tuple[float, float] = (0.05, 0.75),
    uC_range: Tuple[float, float] = (0.05, 0.75),
    rng=None,
    control_mode: str = "constant_after",
    u_total_cap: float = 1.10,
):
    """This function returns a control function that can be passed to the simulator. 
    The returned control function implements a threshold-triggered reform scenario, 
    where the reform intensity is determined by random draws within specified ranges. 
    The control function also ensures that the total reform intensity does not exceed a specified cap.

    Args:
        S_crit (float, optional): defines the threshold for entropy. Defaults to 0.4.
        u_low (Tuple[float, float], optional): defines the control values for base case. Defaults to (0.05, 0.05).
        uG_range (Tuple[float, float], optional): defines the range for the G control value. Defaults to (0.05, 0.75).
        uC_range (Tuple[float, float], optional): defines the range for the C control value. Defaults to (0.05, 0.75).
        rng (_type_, optional): the random number generator. Defaults to None.
        control_mode (str, optional): the control mode. Defaults to "constant_after".
        u_total_cap (float, optional): the total capacity for the controls. Defaults to 1.10.

    Raises:
        ValueError: _description_

    Returns:
        _type_: _description_
    """
    if rng is None:
        rng = np.random.default_rng()

    uG_star = float(rng.uniform(*uG_range))
    uC_star = float(rng.uniform(*uC_range))

    u_sum = uG_star + uC_star
    if u_sum > u_total_cap:
        scale = u_total_cap / u_sum
        uG_star *= scale
        uC_star *= scale

    # Realistic profile parameters, sampled per Monte Carlo run.
    ug_base = float(rng.uniform(max(u_low[0], 0.08), min(0.30, uG_range[1])))
    uc_base = float(rng.uniform(max(u_low[1], 0.08), min(0.30, uC_range[1])))

    ug_start_delay = float(rng.uniform(0.0, 8.0))
    ug_end_delay = float(rng.uniform(24.0, 55.0))
    ug_rise_amp = float(rng.uniform(0.20, 0.55))
    ug_fall_amp = float(rng.uniform(0.08, 0.30))
    ug_k_rise = float(rng.uniform(0.12, 0.35))
    ug_k_fall = float(rng.uniform(0.08, 0.25))

    uc_start_delay = float(rng.uniform(6.0, 18.0))
    uc_end_delay = float(rng.uniform(35.0, 70.0))
    uc_rise_amp = float(rng.uniform(0.15, 0.45))
    uc_fall_amp = float(rng.uniform(0.05, 0.22))
    uc_k_rise = float(rng.uniform(0.10, 0.30))
    uc_k_fall = float(rng.uniform(0.08, 0.22))

    uG_stable = float(np.clip(ug_base + ug_rise_amp - ug_fall_amp, 0.0, 1.0))
    uC_stable = float(np.clip(uc_base + uc_rise_amp - uc_fall_amp, 0.0, 1.0))
    stable_sum = uG_stable + uC_stable
    if stable_sum > u_total_cap:
        sf = u_total_cap / stable_sum
        uG_stable *= sf
        uC_stable *= sf

    triggered = {"on": False, "t_trigger": None}

    def control_func(t, x, params):
        S = float(x[IDX["S"]])
        if not triggered["on"] and S >= S_crit:
            triggered["on"] = True
            triggered["t_trigger"] = float(t)

        if not triggered["on"]:
            return u_low

        if control_mode == "constant_after":
            return float(uG_star), float(uC_star)

        if control_mode == "piecewise_after":
            uG = float(np.clip(uG_star + rng.normal(0, 0.03), 0, 1))
            uC = float(np.clip(uC_star + rng.normal(0, 0.03), 0, 1))
            s = uG + uC
            if s > u_total_cap:
                fac = u_total_cap / s
                uG *= fac
                uC *= fac
            return float(uG), float(uC)

        if control_mode == "realistic_after":
            tau = float(t - triggered["t_trigger"])
            uG = ug_base + ug_rise_amp * sigmoid(tau, ug_start_delay, k=ug_k_rise) - ug_fall_amp * sigmoid(tau, ug_end_delay, k=ug_k_fall)
            uC = uc_base + uc_rise_amp * sigmoid(tau, uc_start_delay, k=uc_k_rise) - uc_fall_amp * sigmoid(tau, uc_end_delay, k=uc_k_fall)
            uG = float(np.clip(uG, 0.0, 1.0))
            uC = float(np.clip(uC, 0.0, 1.0))
            s = uG + uC
            if s > u_total_cap:
                fac = u_total_cap / s
                uG *= fac
                uC *= fac
            return float(uG), float(uC)

        raise ValueError(f"Unknown control_mode: {control_mode}")

    if control_mode == "realistic_after":
        return control_func, (float(uG_stable), float(uC_stable))
    return control_func, (float(uG_star), float(uC_star))


# =============================
# 4) Monte Carlo experiment
# =============================
def monte_carlo_threshold_random_reform(
    x0,
    base_params=None,
    N: int = 500,
    noise_level: float = 0.20,
    S_crit: float = 0.4,
    A_target: float = 0.45,
    S_collapse: float = 0.95,
    u_low: Tuple[float, float] = (0.05, 0.05),
    uG_range: Tuple[float, float] = (0.0, 1.0),
    uC_range: Tuple[float, float] = (0.0, 1.0),
    T_end: float = 200.0,
    num_points: int = 1001,
    seed: int = 2025,
    control_mode: str = "constant_after",
    tail_frac_for_means: float = 1.0,
):
    rng = np.random.default_rng(seed)
    x0 = coerce_x0(x0)
    base_params = ensure_params_instance(base_params)

    def control_low(t, x, params):
        return u_low

    t_base, X_base, U_base = simulate_haldun_extended(
        T_end=T_end,
        params=base_params,
        control_func=control_low,
        x0=x0,
        num_points=num_points,
    )

    S_base = X_base[:, IDX["S"]]
    idx0 = np.where(S_base >= S_crit)[0]
    i0_base = int(idx0[0]) if len(idx0) else 0
    base_post_mean = post_trigger_mean(X_base, i0_base, tail_frac=tail_frac_for_means)

    runs, successes, failures = [], [], []
    success_post_means = []
    u_tot_all, A_end_all, ok_all = [], [], []

    for _ in range(N):
        p_i = perturb_model_params(base_params, noise_level, rng)
        ctrl_i, (uG_star, uC_star) = make_threshold_random_reform_control(
            S_crit=S_crit,
            u_low=u_low,
            uG_range=uG_range,
            uC_range=uC_range,
            rng=rng,
            control_mode=control_mode,
        )

        t, X, U = simulate_haldun_extended(
            T_end=T_end,
            params=p_i,
            control_func=ctrl_i,
            x0=x0,
            num_points=num_points,
        )

        A = X[:, IDX["A"]]
        S = X[:, IDX["S"]]
        idx = np.where(S >= S_crit)[0]
        i0 = int(idx[0]) if len(idx) else 0

        A_post_max = float(np.max(A[i0:])) if i0 < len(A) else float(np.max(A))
        A_post_mean = float(np.mean(A[i0:]))
        A_end = float(A[-1])
        S_end = float(S[-1])
        success = (A_post_mean >= A_target) and (S_end < S_collapse)

        rec = {
            "t": t,
            "X": X,
            "U": U,
            "uG_star": float(uG_star),
            "uC_star": float(uC_star),
            "u_total": float(uG_star + uC_star),
            "i0": i0,
            "A_post_max": A_post_max,
            "A_post_mean": A_post_mean,
            "A_end": A_end,
            "S_end": S_end,
            "C_end": float(X[-1, IDX["C"]]),
            "success": bool(success),
        }
        runs.append(rec)
        u_tot_all.append(rec["u_total"])
        A_end_all.append(A_end)
        ok_all.append(success)

        if success:
            successes.append(rec)
            success_post_means.append(post_trigger_mean(X, i0, tail_frac=tail_frac_for_means))
        else:
            failures.append(rec)

    u_tot_all = np.array(u_tot_all)
    A_end_all = np.array(A_end_all)
    ok_all = np.array(ok_all, dtype=bool)
    success_post_means = np.array(success_post_means) if len(success_post_means) else np.zeros((0, X_base.shape[1]))

    diff_order = ["E", "L", "K", "T", "M", "C"]
    if success_post_means.shape[0] > 0:
        diffs = np.column_stack([
            success_post_means[:, IDX[var]] - base_post_mean[IDX[var]] for var in diff_order
        ])
        mu = diffs.mean(axis=0)
        se = diffs.std(axis=0, ddof=1) / np.sqrt(diffs.shape[0]) if diffs.shape[0] > 1 else np.zeros(len(diff_order))
        ci95 = 1.96 * se
    else:
        diffs = np.zeros((0, len(diff_order)))
        mu = np.zeros(len(diff_order))
        ci95 = np.zeros(len(diff_order))

    return {
        "t_base": t_base,
        "X_base": X_base,
        "U_base": U_base,
        "i0_base": i0_base,
        "base_post_mean": base_post_mean,
        "runs": runs,
        "successes": successes,
        "failures": failures,
        "u_total_all": u_tot_all,
        "A_end_all": A_end_all,
        "ok_all": ok_all,
        "success_post_means": success_post_means,
        "diff_order": diff_order,
        "diffs_success_minus_base": diffs,
        "diff_mu": mu,
        "diff_ci95": ci95,
    }


# =============================
# 5) Visualization
# =============================
def plot_mc_with_diffs_bilingual(
    summary,
    lang: str = "EN",
    A_target: float = 0.45,
    max_lines: int = 500,
    ci_color: str = "black",
    success_color: str = "tab:green",
    failure_color: str = "tab:red",
    baseline_color: str = "black",
    savepath: str | None = None,
    show: bool = True,
):
    lang = _get_lang(lang)
    L = LABELS[lang]

    successes = summary["successes"]
    failures = summary["failures"]
    t_base = summary["t_base"]
    X_base = summary["X_base"]
    i0_base = summary["i0_base"]

    if len(successes) > 0:
        A_mat = np.vstack([r["X"][:, IDX["A"]] for r in successes])
        A_mean = A_mat.mean(axis=0)
    else:
        A_mean = None

    diffs = summary.get("diffs_success_minus_base", np.zeros((0, 6)))
    mu = summary.get("diff_mu", np.zeros(6))
    ci = summary.get("diff_ci95", np.zeros(6))
    u_tot_all = summary["u_total_all"]
    A_end_all = summary["A_end_all"]
    ok_all = summary["ok_all"]

    fig = plt.figure(figsize=(14.6, 8.8), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.10, 0.90], hspace=0.25, wspace=0.22)

    # Panel A: spaghetti A(t)
    ax1 = fig.add_subplot(gs[0, :])
    for r in failures[:max_lines]:
        ax1.plot(r["t"], r["X"][:, IDX["A"]], alpha=0.06, lw=1.0, color=failure_color)
    for r in successes[:max_lines]:
        ax1.plot(r["t"], r["X"][:, IDX["A"]], alpha=0.07, lw=1.0, color=success_color)

    ax1.plot(t_base, X_base[:, IDX["A"]], lw=2.6, ls="--", color=baseline_color, label=L["baseline"])
    if A_mean is not None:
        ax1.plot(t_base, A_mean, lw=3.2, color=success_color, label=L["mean_success"])

    ax1.axhline(A_target, ls="--", lw=1.6, alpha=0.9, label=L["target_A"])
    ax1.axvline(t_base[i0_base], ls=":", lw=1.6, alpha=0.9, label=L["trigger_time"])
    ax1.set_title(L["title_spaghetti"])
    ax1.set_xlabel(L["xlabel_time"])
    ax1.set_ylabel(L["ylabel_A"])
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.18)
    ax1.legend(loc="upper right", framealpha=0.95)

    # Panel B: scatter u_total vs A_end
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.scatter(u_tot_all[~ok_all], A_end_all[~ok_all], alpha=0.30, color="#803333", s=22, label=L["fail"])
    ax2.scatter(u_tot_all[ok_all], A_end_all[ok_all], alpha=0.38, color="#275ba0", s=26, label=L["succ"])
    ax2.axhline(A_target, ls="--", lw=1.4, alpha=0.9)
    ax2.set_title(L["title_scatter"])
    ax2.set_xlabel(L["xlabel_utot"])
    ax2.set_ylabel(L["ylabel_Aend"])
    ax2.grid(True, alpha=0.22)
    ax2.legend(framealpha=0.95)

    # Panel C: structural deltas including Umran C
    ax3 = fig.add_subplot(gs[1, 1])
    if diffs.shape[0] == 0:
        ax3.text(0.5, 0.5, L["no_success"], ha="center", va="center")
        ax3.axis("off")
    else:
        x = np.arange(len(L["delta_labels"]))
        ax3.bar(x, mu, color=["#275ba0" if m > 0 else "#803333" for m in mu])
        ax3.errorbar(x, mu, yerr=ci, fmt="none", capsize=6, lw=2.0, ecolor=ci_color)
        ax3.axhline(0, lw=1.2, alpha=0.85)
        ax3.set_xticks(x)
        ax3.set_xticklabels(L["delta_labels"], rotation=0)
        ax3.set_ylabel(L["ylabel_deltas"])
        ax3.set_title(L["title_deltas"])
        ax3.grid(True, axis="y", alpha=0.22)

    plt.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_monte_carlo_results(summary, S_crit: float = 0.4, A_target: float = 0.45, max_spaghetti: int = 500):
    """Backward-compatible English wrapper."""
    return plot_mc_with_diffs_bilingual(summary, lang="EN", A_target=A_target, max_lines=max_spaghetti)


if __name__ == "__main__":
    params = ModelParams()

    # x = [A, E, L, M, S, K, T, C]
    x0 = np.array([0.70, 0.50, 0.30, 0.60, 0.20, 0.50, 0.20, 0.20], dtype=float)

    entropy_threshold = 0.70
    asabiyyah_target = 0.60

    summary = monte_carlo_threshold_random_reform(
        x0=x0,
        base_params=params,
        N=3000,
        noise_level=0.70,
        S_crit=entropy_threshold,
        A_target=asabiyyah_target,
        u_low=(0.05, 0.05),
        uG_range=(0.05, 0.60),
        uC_range=(0.05, 0.60),
        T_end=80.0,
        num_points=1001,
        seed=2025,
        control_mode="realistic_after",
        tail_frac_for_means=1.0,
    )

    plot_mc_with_diffs_bilingual(
        summary,
        lang="EN",
        A_target=asabiyyah_target,
        max_lines=500,
        ci_color="black",
        savepath="monte_carlo_umran_EN.png",
    )
    plot_mc_with_diffs_bilingual(
        summary,
        lang="TR",
        A_target=asabiyyah_target,
        max_lines=500,
        ci_color="black",
        savepath="monte_carlo_umran_TR.png",
    )
