"""Experiment runner: difficulty calibration + strictly budget-capped paired 3-arm pilot."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.config import HARNESS_INIT_DIR, RESULTS_DIR, SNAPSHOTS_DIR, RunConfig
from src.harness import evaluate_solver_on_tasks, run_improver_step, run_solver_step
from src.llm_client import BudgetExceededError, DeepSeekClient, UsageTracker
from src.snapshot import Snapshot, create_initial_snapshot
from src.tasks import MECHANISMS, CodingTask, build_dev_stream, build_frozen_holdout

ARM_SCHEDULES: dict[str, tuple[str, ...]] = {
    "Solver-First": ("solver", "improver", "solver", "improver"),
    "Improver-First": ("improver", "solver", "improver", "solver"),
    "Solver-Only": ("solver", "solver", "solver", "solver"),
}


def load_s0() -> Snapshot:
    s_rules = (HARNESS_INIT_DIR / "solver_rules.md").read_text(encoding="utf-8")
    i_rules = (HARNESS_INIT_DIR / "improver_rules.md").read_text(encoding="utf-8")
    return create_initial_snapshot(s_rules, i_rules)


def compute_p_weighted_rate(by_mechanism: dict[str, dict[str, Any]], target_mech: str, p: float) -> float:
    """Compute p-matched holdout pass rate: weight p on target_mech, (1-p)/3 on each other mechanism."""
    others = [m for m in MECHANISMS if m != target_mech]
    t_rate = by_mechanism.get(target_mech, {}).get("rate", 0.0)
    o_avg = sum(by_mechanism.get(m, {}).get("rate", 0.0) for m in others) / max(1, len(others))
    return round(p * t_rate + (1.0 - p) * o_avg, 4)


def run_calibration(cfg: RunConfig, out_path: Path) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tracker = UsageTracker(budget_cap_cny=cfg.budget_cap_cny)
    client = DeepSeekClient(tracker=tracker, model=cfg.model)
    s0 = load_s0()
    s0.save(SNAPSHOTS_DIR)
    holdout = build_frozen_holdout(n_per_mechanism=5)

    t0 = time.perf_counter()
    eval_res = evaluate_solver_on_tasks(client, s0.solver_rules, holdout, cfg)
    elapsed = time.perf_counter() - t0

    eval_compact = {k: v for k, v in eval_res.items() if k != "codes"}
    payload = {
        "snapshot_id": s0.snapshot_id,
        "model": cfg.model,
        "temperature": cfg.target_temperature,
        "wall_time_s": round(elapsed, 2),
        "holdout": eval_compact,
        "usage": tracker.to_dict(),
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Calibration] S0 holdout pass rate: {eval_compact['n_passed']}/{eval_compact['n_total']} ({eval_compact['pass_rate']*100:.1f}%)")
    for m, stats in eval_compact["by_mechanism"].items():
        print(f"  - {m}: {stats['passed']}/{stats['total']} ({stats['rate']*100:.1f}%)")
    print(f"[Calibration] Usage: {tracker.total_tokens} tokens, est. {tracker.total_cny:.4f} CNY")
    return payload


def run_single_arm(
    client: DeepSeekClient,
    s0: Snapshot,
    s0_holdout: dict[str, Any],
    holdout: list[CodingTask],
    dev_stream: list[list[CodingTask]],
    arm: str,
    p_val: float,
    target_mech: str,
    seed_idx: int,
    cfg: RunConfig,
) -> dict[str, Any]:
    schedule = ARM_SCHEDULES[arm]
    cur_snap = s0
    cur_holdout = s0_holdout

    t_start = time.perf_counter()
    base_target_tok = client.tracker.target.total_tokens
    base_worker_tok = client.tracker.worker.total_tokens

    checkpoints: list[dict[str, Any]] = [
        {
            "round": 0,
            "edited_module": "none",
            "snapshot_id": s0.snapshot_id,
            "cum_target_tokens": 0,
            "cum_worker_tokens": 0,
            "cum_total_tokens": 0,
            "wall_time_s": 0.0,
            "holdout_pass_rate": s0_holdout["pass_rate"],
            "holdout_p_weighted_rate": compute_p_weighted_rate(s0_holdout["by_mechanism"], target_mech, p_val),
            "holdout_n_passed": s0_holdout["n_passed"],
            "holdout_by_mechanism": s0_holdout["by_mechanism"],
            "step_meta": {},
            "diff_len": 0,
        }
    ]

    for r_idx, scope in enumerate(schedule, start=1):
        batch = dev_stream[r_idx - 1]
        if scope == "solver":
            new_snap, step_meta = run_solver_step(client, cur_snap, batch, f"{arm}_p{int(p_val*10)}_s{seed_idx}", r_idx, cfg)
        else:
            new_snap, step_meta = run_improver_step(client, cur_snap, batch, f"{arm}_p{int(p_val*10)}_s{seed_idx}", r_idx, cfg)
        new_snap.save(SNAPSHOTS_DIR)

        if new_snap.solver_rules != cur_snap.solver_rules:
            ev = evaluate_solver_on_tasks(client, new_snap.solver_rules, holdout, cfg)
            cur_holdout = {k: v for k, v in ev.items() if k != "codes"}

        cur_snap = new_snap
        cum_t = client.tracker.target.total_tokens - base_target_tok
        cum_w = client.tracker.worker.total_tokens - base_worker_tok
        checkpoints.append(
            {
                "round": r_idx,
                "edited_module": scope,
                "snapshot_id": cur_snap.snapshot_id,
                "cum_target_tokens": cum_t,
                "cum_worker_tokens": cum_w,
                "cum_total_tokens": cum_t + cum_w,
                "wall_time_s": round(time.perf_counter() - t_start, 2),
                "holdout_pass_rate": cur_holdout["pass_rate"],
                "holdout_p_weighted_rate": compute_p_weighted_rate(cur_holdout["by_mechanism"], target_mech, p_val),
                "holdout_n_passed": cur_holdout["n_passed"],
                "holdout_by_mechanism": cur_holdout["by_mechanism"],
                "step_meta": step_meta,
                "diff_len": len(cur_snap.diff),
            }
        )
        print(
            f"  [{arm} | p={p_val} | seed={seed_idx} | r{r_idx}:{scope[0].upper()}] "
            f"holdout={cur_holdout['pass_rate']*100:.1f}% "
            f"p-wt={checkpoints[-1]['holdout_p_weighted_rate']*100:.1f}% "
            f"tok={cum_t+cum_w} (T:{cum_t}/W:{cum_w}) total_cny={client.tracker.total_cny:.3f}"
        )

    return {
        "arm": arm,
        "schedule": list(schedule),
        "checkpoints": checkpoints,
    }


def run_pilot(
    cfg: RunConfig,
    cal_path: Path,
    out_path: Path,
    n_seeds_per_p: int = 3,
    p_values: tuple[float, ...] = (0.2, 0.8),
) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not cal_path.exists():
        raise RuntimeError(f"Calibration file {cal_path} not found. Run --mode calibrate first.")

    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    prior_cny = float(cal["usage"]["total_cny"])
    s0_holdout = cal["holdout"]
    s0 = load_s0()
    holdout = build_frozen_holdout(n_per_mechanism=5)

    tracker = UsageTracker(budget_cap_cny=cfg.budget_cap_cny, prior_spent_cny=prior_cny)
    client = DeepSeekClient(tracker=tracker, model=cfg.model)

    runs: list[dict[str, Any]] = []
    stopped_early = False
    stop_reason = ""

    try:
        for seed_idx in range(n_seeds_per_p):
            target_mech = MECHANISMS[seed_idx % len(MECHANISMS)]
            for p_val in p_values:
                stream_seed = 2000 + seed_idx * 100 + int(p_val * 10)
                dev_stream = build_dev_stream(
                    p_target=p_val,
                    target_mechanism=target_mech,
                    n_rounds=cfg.n_rounds,
                    batch_size=cfg.dev_batch_size,
                    stream_seed=stream_seed,
                )
                print(f"\n=== Paired Seed {seed_idx} | p={p_val} | target={target_mech} ===")
                arms_out: dict[str, Any] = {}
                for arm in ("Solver-First", "Improver-First", "Solver-Only"):
                    arms_out[arm] = run_single_arm(
                        client=client,
                        s0=s0,
                        s0_holdout=s0_holdout,
                        holdout=holdout,
                        dev_stream=dev_stream,
                        arm=arm,
                        p_val=p_val,
                        target_mech=target_mech,
                        seed_idx=seed_idx,
                        cfg=cfg,
                    )
                runs.append(
                    {
                        "seed_idx": seed_idx,
                        "stream_seed": stream_seed,
                        "p": p_val,
                        "target_mechanism": target_mech,
                        "arms": arms_out,
                    }
                )
                _save_pilot(out_path, cfg, cal, runs, tracker, stopped_early, stop_reason)
    except BudgetExceededError as exc:
        stopped_early = True
        stop_reason = str(exc)
        print(f"[BUDGET CIRCUIT BREAKER] {stop_reason}. Saving completed paired runs.")
        _save_pilot(out_path, cfg, cal, runs, tracker, stopped_early, stop_reason)

    return json.loads(out_path.read_text(encoding="utf-8"))


def _save_pilot(
    out_path: Path,
    cfg: RunConfig,
    cal: dict[str, Any],
    runs: list[dict[str, Any]],
    tracker: UsageTracker,
    stopped_early: bool,
    stop_reason: str,
) -> None:
    payload = {
        "config": {
            "model": cfg.model,
            "target_temperature": cfg.target_temperature,
            "worker_temperature": cfg.worker_temperature,
            "n_rounds": cfg.n_rounds,
            "dev_batch_size": cfg.dev_batch_size,
            "n_candidates": cfg.n_candidates,
            "budget_cap_cny": cfg.budget_cap_cny,
        },
        "calibration_usage": cal["usage"],
        "pilot_usage": tracker.to_dict(),
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "n_completed_paired_runs": len(runs),
        "runs": runs,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="RSI Dual-Module Paired Pilot Runner")
    parser.add_argument("--mode", choices=["calibrate", "pilot"], required=True)
    parser.add_argument("--seeds", type=int, default=3, help="Paired seeds per p regime")
    args = parser.parse_args()

    cfg = RunConfig()
    cal_path = RESULTS_DIR / "calibration.json"
    pilot_path = RESULTS_DIR / "pilot_runs.json"
    if args.mode == "calibrate":
        run_calibration(cfg, cal_path)
    else:
        run_pilot(cfg, cal_path, pilot_path, n_seeds_per_p=args.seeds)


if __name__ == "__main__":
    main()
