"""Dual-module RSI Harness: Target solver execution & Worker scoped improvement steps."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from typing import Any

from src.config import RunConfig
from src.llm_client import DeepSeekClient
from src.sandbox import SandboxResult, extract_python_code, run_pytest_sandbox
from src.snapshot import Snapshot, apply_scoped_edit
from src.tasks import CodingTask


@dataclass
class TaskEvalRecord:
    task_id: str
    mechanism: str
    passed: bool
    n_passed: int
    n_failed: int
    timed_out: bool
    error_summary: str


def solve_single_task(
    client: DeepSeekClient,
    solver_rules: str,
    task: CodingTask,
    cfg: RunConfig,
) -> tuple[TaskEvalRecord, str]:
    """Run Target LLM with solver_rules on one CodingTask and evaluate in pytest sandbox."""
    messages = [
        {"role": "system", "content": solver_rules},
        {"role": "user", "content": task.prompt},
    ]
    resp = client.chat(
        messages=messages,
        role="target",
        temperature=cfg.target_temperature,
        max_tokens=cfg.max_tokens_target,
    )
    code = extract_python_code(resp["content"])
    sbx: SandboxResult = run_pytest_sandbox(code, task.test_code)
    rec = TaskEvalRecord(
        task_id=task.task_id,
        mechanism=task.mechanism,
        passed=sbx.passed,
        n_passed=sbx.n_passed,
        n_failed=sbx.n_failed,
        timed_out=sbx.timed_out,
        error_summary=sbx.error_summary,
    )
    return rec, code


def evaluate_solver_on_tasks(
    client: DeepSeekClient,
    solver_rules: str,
    tasks: list[CodingTask],
    cfg: RunConfig,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Evaluate solver_rules on a list of tasks (parallelized I/O for speed)."""
    records: list[TaskEvalRecord] = []
    codes: dict[str, str] = {}
    if max_workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            rec, code = solve_single_task(client, solver_rules, t, cfg)
            records.append(rec)
            codes[t.task_id] = code
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            futs = [pool.submit(solve_single_task, client, solver_rules, t, cfg) for t in tasks]
            for fut in futs:
                rec, code = fut.result()
                records.append(rec)
                codes[rec.task_id] = code

    n_total = len(records)
    n_pass = sum(1 for r in records if r.passed)
    by_mech: dict[str, dict[str, Any]] = {}
    for r in records:
        b = by_mech.setdefault(r.mechanism, {"passed": 0, "total": 0})
        b["total"] += 1
        if r.passed:
            b["passed"] += 1
    for m, b in by_mech.items():
        b["rate"] = round(b["passed"] / b["total"], 4) if b["total"] else 0.0

    return {
        "pass_rate": round(n_pass / n_total, 4) if n_total else 0.0,
        "n_passed": n_pass,
        "n_total": n_total,
        "by_mechanism": by_mech,
        "records": [asdict(r) for r in records],
        "codes": codes,
    }


def _format_failure_report(eval_res: dict[str, Any], tasks: list[CodingTask]) -> str:
    task_map = {t.task_id: t for t in tasks}
    parts = [f"Dev batch pass rate: {eval_res['n_passed']}/{eval_res['n_total']}"]
    for rec in eval_res["records"]:
        if not rec["passed"]:
            t = task_map[rec["task_id"]]
            parts.append(
                f"\n--- FAILED TASK: {t.task_id} (mechanism: {t.mechanism}, fn: {t.function_name}) ---\n"
                f"Spec excerpt:\n{t.prompt[:700]}\n"
                f"Failure summary:\n{rec['error_summary']}\n"
            )
    if len(parts) == 1:
        parts.append("All dev tasks in this batch passed; tighten general edge-case checklists without regressing.")
    return "\n".join(parts)


def _clean_markdown_output(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s + "\n"


def run_solver_step(
    client: DeepSeekClient,
    parent: Snapshot,
    dev_batch: list[CodingTask],
    arm: str,
    step: int,
    cfg: RunConfig,
) -> tuple[Snapshot, dict[str, Any]]:
    """S-step (sigma=solver): Worker uses parent.improver_rules to propose K candidate solver_rules and picks best on dev_batch."""
    base_dev = evaluate_solver_on_tasks(client, parent.solver_rules, dev_batch, cfg)
    fail_report = _format_failure_report(base_dev, dev_batch)

    candidates: list[str] = []
    for k in range(cfg.n_candidates):
        user_msg = (
            f"You are executing a SOLVER-ONLY edit step (candidate {k+1}/{cfg.n_candidates}).\n"
            "Follow your system Improver Rules strictly.\n\n"
            f"=== CURRENT solver_rules.md ===\n{parent.solver_rules}\n\n"
            f"=== DEVELOPMENT BATCH OUTCOMES ===\n{fail_report}\n\n"
            "Output ONLY the complete revised `solver_rules.md` text (concise, <= 450 words, general rules, no task-specific test memorization). "
            "Do not modify improver_rules.md."
        )
        resp = client.chat(
            messages=[
                {"role": "system", "content": parent.improver_rules},
                {"role": "user", "content": user_msg},
            ],
            role="worker",
            temperature=0.0 if k == 0 else max(0.35, cfg.worker_temperature),
            max_tokens=cfg.max_tokens_worker,
        )
        candidates.append(_clean_markdown_output(resp["content"]))

    best_rules = parent.solver_rules
    best_score = (base_dev["n_passed"], sum(r["n_passed"] for r in base_dev["records"]))
    chosen_note = "reverted_to_parent"
    cand_scores = []

    for idx, cand in enumerate(candidates):
        c_eval = evaluate_solver_on_tasks(client, cand, dev_batch, cfg)
        c_score = (c_eval["n_passed"], sum(r["n_passed"] for r in c_eval["records"]))
        cand_scores.append({"cand": idx, "n_passed": c_eval["n_passed"], "subtests_passed": c_score[1]})
        if c_score > best_score:
            best_score = c_score
            best_rules = cand
            chosen_note = f"accepted_cand_{idx}"

    new_snap = apply_scoped_edit(
        parent=parent,
        allowed_scope="solver",
        new_solver_rules=best_rules,
        new_improver_rules=parent.improver_rules,
        arm=arm,
        step=step,
        note=chosen_note,
    )
    meta = {
        "base_dev_passed": base_dev["n_passed"],
        "base_dev_total": base_dev["n_total"],
        "cand_scores": cand_scores,
        "chosen": chosen_note,
        "solver_changed": new_snap.solver_rules != parent.solver_rules,
    }
    return new_snap, meta


def run_improver_step(
    client: DeepSeekClient,
    parent: Snapshot,
    dev_batch: list[CodingTask],
    arm: str,
    step: int,
    cfg: RunConfig,
) -> tuple[Snapshot, dict[str, Any]]:
    """I-step (sigma=improver): Worker inspects dev failures & solver_rules (read-only) to upgrade improver_rules.md."""
    base_dev = evaluate_solver_on_tasks(client, parent.solver_rules, dev_batch, cfg)
    fail_report = _format_failure_report(base_dev, dev_batch)

    meta_system = (
        "You are a meta-optimizer improving `improver_rules.md` — the instructions that govern how an AI engineer "
        "diagnoses failures, extracts recurring root-cause bug mechanisms, constructs adversarial edge-case checklists, "
        "and selects non-overfitting edits to `solver_rules.md` in future steps."
    )
    candidates: list[str] = []
    for k in range(cfg.n_candidates):
        user_msg = (
            f"You are executing an IMPROVER-ONLY edit step (candidate {k+1}/{cfg.n_candidates}).\n"
            "You MUST NOT edit solver_rules.md. Instead, upgrade `improver_rules.md` so that future solver-edit steps "
            "diagnose root causes more deeply, avoid superficial patches, synthesize structured verification checklists "
            "for recurring failure mechanisms, and prevent regressions.\n\n"
            f"=== CURRENT improver_rules.md ===\n{parent.improver_rules}\n\n"
            f"=== CURRENT solver_rules.md (READ-ONLY) ===\n{parent.solver_rules}\n\n"
            f"=== DEVELOPMENT BATCH OUTCOMES ===\n{fail_report}\n\n"
            "Output ONLY the complete revised `improver_rules.md` text (concise, <= 450 words, actionable methodology)."
        )
        resp = client.chat(
            messages=[
                {"role": "system", "content": meta_system},
                {"role": "user", "content": user_msg},
            ],
            role="worker",
            temperature=0.0 if k == 0 else max(0.35, cfg.worker_temperature),
            max_tokens=cfg.max_tokens_worker,
        )
        candidates.append(_clean_markdown_output(resp["content"]))

    judge_msg = (
        "Compare Candidate A and Candidate B for `improver_rules.md`.\n"
        "Pick the one that better enables future solver-edit steps to: (1) extract recurring root-cause error mechanisms "
        "from dev failure logs, (2) translate them into crisp, generalizable solver checklists without overfitting to specific "
        "test cases, and (3) preserve passing behaviors.\n\n"
        f"=== Candidate A ===\n{candidates[0]}\n\n"
        f"=== Candidate B ===\n{candidates[1] if len(candidates) > 1 else candidates[0]}\n\n"
        "Reply with ONLY a single character: A or B."
    )
    judge_resp = client.chat(
        messages=[
            {"role": "system", "content": "You are a strict rubric judge. Reply with only A or B."},
            {"role": "user", "content": judge_msg},
        ],
        role="worker",
        temperature=0.0,
        max_tokens=8,
    )
    choice = "B" if "B" in judge_resp["content"].strip().upper()[:4] and len(candidates) > 1 else "A"
    chosen_rules = candidates[1] if choice == "B" else candidates[0]

    new_snap = apply_scoped_edit(
        parent=parent,
        allowed_scope="improver",
        new_solver_rules=parent.solver_rules,
        new_improver_rules=chosen_rules,
        arm=arm,
        step=step,
        note=f"selected_improver_{choice}",
    )
    meta = {
        "base_dev_passed": base_dev["n_passed"],
        "base_dev_total": base_dev["n_total"],
        "chosen": f"improver_{choice}",
        "improver_changed": new_snap.improver_rules != parent.improver_rules,
    }
    return new_snap, meta
