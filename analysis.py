"""Statistical analysis and publication-quality plotting for the RSI paired pilot experiment."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import RESULTS_DIR

ARMS = ("Solver-First", "Improver-First", "Solver-Only")
ARM_COLORS = {
    "Solver-First": "#2563EB",
    "Improver-First": "#DC2626",
    "Solver-Only": "#4B5563",
}
ARM_MARKERS = {
    "Solver-First": "o",
    "Improver-First": "s",
    "Solver-Only": "^",
}


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    if len(arr) <= 1:
        v = float(arr[0]) if len(arr) == 1 else 0.0
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_pilot(pilot_path: Path) -> dict[str, Any]:
    data = json.loads(pilot_path.read_text(encoding="utf-8"))
    runs = data["runs"]
    n_rounds = int(data["config"]["n_rounds"])
    p_values = sorted({r['p'] for r in runs})

    summary: dict[str, Any] = {
        "n_completed_paired_runs": len(runs),
        "stopped_early": data.get("stopped_early", False),
        "stop_reason": data.get("stop_reason", ""),
        "pilot_usage": data["pilot_usage"],
        "by_p": {},
    }

    for p in p_values:
        p_runs = [r for r in runs if r['p'] == p]
        p_key = str(p)
        rounds_summary = []
        for r_idx in range(n_rounds + 1):
            arm_stats: dict[str, Any] = {}
            for arm in ARMS:
                rates = [run['arms'][arm]['checkpoints'][r_idx]['holdout_pass_rate'] for run in p_runs]
                pw_rates = [run['arms'][arm]['checkpoints'][r_idx]['holdout_p_weighted_rate'] for run in p_runs]
                tot_toks = [run['arms'][arm]['checkpoints'][r_idx]['cum_total_tokens'] for run in p_runs]
                tgt_toks = [run['arms'][arm]['checkpoints'][r_idx]['cum_target_tokens'] for run in p_runs]
                wrk_toks = [run['arms'][arm]['checkpoints'][r_idx]['cum_worker_tokens'] for run in p_runs]
                arm_stats[arm] = {
                    "mean_rate": round(float(np.mean(rates)), 4),
                    "se_rate": round(float(np.std(rates, ddof=1) / np.sqrt(len(rates))) if len(rates) > 1 else 0.0, 4),
                    "mean_p_weighted": round(float(np.mean(pw_rates)), 4),
                    "mean_total_tokens": int(round(float(np.mean(tot_toks)))),
                    "mean_target_tokens": int(round(float(np.mean(tgt_toks)))),
                    "mean_worker_tokens": int(round(float(np.mean(wrk_toks)))),
                    "per_seed_rates": rates,
                }
            # Paired Delta = Q(Improver-First) - Q(Solver-First)
            deltas = [
                run['arms']['Improver-First']['checkpoints'][r_idx]['holdout_pass_rate']
                - run['arms']['Solver-First']['checkpoints'][r_idx]['holdout_pass_rate']
                for run in p_runs
            ]
            pw_deltas = [
                run['arms']['Improver-First']['checkpoints'][r_idx]['holdout_p_weighted_rate']
                - run['arms']['Solver-First']['checkpoints'][r_idx]['holdout_p_weighted_rate']
                for run in p_runs
            ]
            ci_lo, ci_hi = bootstrap_ci(deltas)
            rounds_summary.append(
                {
                    "round": r_idx,
                    "n_seeds": len(p_runs),
                    "arms": arm_stats,
                    "delta_IF_minus_SF": {
                        "mean": round(float(np.mean(deltas)), 4),
                        "se": round(float(np.std(deltas, ddof=1) / np.sqrt(len(deltas))) if len(deltas) > 1 else 0.0, 4),
                        "boot_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                        "per_seed": [round(d, 4) for d in deltas],
                    },
                    "delta_p_weighted_IF_minus_SF": {
                        "mean": round(float(np.mean(pw_deltas)), 4),
                        "per_seed": [round(d, 4) for d in pw_deltas],
                    },
                }
            )
        summary["by_p"][p_key] = {
            "p": p,
            "n_seeds": len(p_runs),
            "target_mechanisms": [r["target_mechanism"] for r in p_runs],
            "rounds": rounds_summary,
        }
    return summary


def plot_pilot_curves(summary: dict[str, Any], out_png: Path) -> None:
    p_keys = sorted(summary["by_p"].keys(), key=lambda x: float(x))
    n_cols = max(1, len(p_keys))
    fig, axes = plt.subplots(2, n_cols, figsize=(6.2 * n_cols, 7.6), sharex=True, squeeze=False)
    fig.patch.set_facecolor("white")

    for col, pk in enumerate(p_keys):
        pdata = summary["by_p"][pk]
        p_val = pdata["p"]
        n_seeds = pdata["n_seeds"]
        rounds = [r["round"] for r in pdata["rounds"]]

        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        for arm in ARMS:
            means = np.array([r["arms"][arm]["mean_rate"] * 100.0 for r in pdata["rounds"]])
            ses = np.array([r["arms"][arm]["se_rate"] * 100.0 for r in pdata["rounds"]])
            ax_top.plot(
                rounds,
                means,
                label=arm,
                color=ARM_COLORS[arm],
                marker=ARM_MARKERS[arm],
                linewidth=2.2,
                markersize=6.5,
            )
            if n_seeds > 1:
                ax_top.fill_between(rounds, means - ses, means + ses, color=ARM_COLORS[arm], alpha=0.14)

        # Annotate average cumulative tokens at each round (average across SF & IF)
        avg_toks_k = [
            (r['arms']['Solver-First']['mean_total_tokens'] + r['arms']['Improver-First']['mean_total_tokens']) / 2000.0
            for r in pdata["rounds"]
        ]
        regime_lbl = "Low Recurrence" if p_val < 0.5 else "High Recurrence"
        ax_top.set_title(f"{regime_lbl} (p = {p_val:.1f}, n = {n_seeds} paired seeds)", fontsize=12, fontweight="bold", pad=10)
        ax_top.set_ylabel("Frozen Holdout Pass Rate (%)", fontsize=10.5)
        ax_top.set_ylim(25, 95)
        ax_top.grid(True, linestyle="--", alpha=0.35)
        ax_top.legend(loc="best", frameon=True, fontsize=9.5)

        # Bottom panel: Paired Delta = Q(Improver-First) - Q(Solver-First)
        d_means = np.array([r["delta_IF_minus_SF"]["mean"] * 100.0 for r in pdata["rounds"]])
        d_ses = np.array([r["delta_IF_minus_SF"]["se"] * 100.0 for r in pdata["rounds"]])
        ax_bot.axhline(0.0, color="#111827", linestyle="--", linewidth=1.2, alpha=0.8)
        ax_bot.errorbar(
            rounds,
            d_means,
            yerr=d_ses if n_seeds > 1 else None,
            color="#7C3AED",
            marker="D",
            linewidth=2.2,
            markersize=6.5,
            capsize=4,
            label="Δ = Improver-First − Solver-First",
        )
        ax_bot.fill_between(rounds, 0, d_means, where=(d_means >= 0), color="#16A34A", alpha=0.12, interpolate=True)
        ax_bot.fill_between(rounds, 0, d_means, where=(d_means < 0), color="#DC2626", alpha=0.12, interpolate=True)
        ax_bot.set_ylabel("Paired Δ (percentage points)", fontsize=10.5)
        ax_bot.set_xticks(rounds)
        ax_bot.set_xticklabels([f"R{r}\n(~{tk:.0f}k tok)" for r, tk in zip(rounds, avg_toks_k)], fontsize=9)
        ax_bot.set_xlabel("Iteration Round (Mean Cumulative Tokens)", fontsize=10.5)
        ax_bot.set_ylim(-25, 25)
        ax_bot.grid(True, linestyle="--", alpha=0.35)
        ax_bot.legend(loc="best", frameon=True, fontsize=9)

    fig.suptitle(
        "Dual-Module RSI Pilot: Solver-First vs. Improver-First vs. Solver-Only (deepseek-chat, 20-task Frozen Holdout)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def print_tables(summary: dict[str, Any]) -> None:
    for pk, pdata in summary["by_p"].items():
        print(f"\n=== Regime p = {pdata['p']} (n={pdata['n_seeds']} paired seeds; targets={pdata['target_mechanisms']}) ===")
        print("Round | Solver-First | Improver-First | Solver-Only | Delta (IF-SF) [95% Boot CI] | Mean Tok (SF/IF)")
        for r in pdata["rounds"]:
            sf = r["arms"]["Solver-First"]
            imf = r["arms"]["Improver-First"]
            so = r["arms"]["Solver-Only"]
            d = r["delta_IF_minus_SF"]
            print(
                f"  R{r['round']}  | "
                f"{sf['mean_rate']*100:5.1f}% (±{sf['se_rate']*100:3.1f}) | "
                f"{imf['mean_rate']*100:5.1f}% (±{imf['se_rate']*100:3.1f})   | "
                f"{so['mean_rate']*100:5.1f}% (±{so['se_rate']*100:3.1f}) | "
                f"{d['mean']*100:+5.1f}pp [{d['boot_ci95'][0]*100:+5.1f}, {d['boot_ci95'][1]*100:+5.1f}] | "
                f"{sf['mean_total_tokens']//1000}k / {imf['mean_total_tokens']//1000}k"
            )


def main() -> None:
    pilot_path = RESULTS_DIR / "pilot_runs.json"
    summary = summarize_pilot(pilot_path)
    (RESULTS_DIR / "summary_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print_tables(summary)
    out_png = RESULTS_DIR / "pilot_curves.png"
    plot_pilot_curves(summary, out_png)
    print(f"\nSaved plot to {out_png}")


if __name__ == "__main__":
    main()
