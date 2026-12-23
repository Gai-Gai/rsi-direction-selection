"""Immutable versioned Snapshot and strict edit-scope (sigma) enforcement."""
from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from src.config import SNAPSHOTS_DIR

EditScope = Literal["none", "solver", "improver"]


class ScopeViolationError(ValueError):
    """Raised when an edit attempts to modify a module outside the permitted scope sigma."""


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    parent_id: str | None
    step: int
    arm: str
    edited_module: EditScope
    solver_rules: str
    improver_rules: str
    diff: str
    created_at: str
    note: str = ""

    def save(self, directory: Path = SNAPSHOTS_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.snapshot_id}.json"
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "Snapshot":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def compute_unified_diff(old_text: str, new_text: str, filename: str) -> str:
    lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
    )
    return "".join(lines)


def _make_snapshot_id(arm: str, step: int, edited_module: str, solver_rules: str, improver_rules: str) -> str:
    h = hashlib.sha256(f"{arm}|{step}|{edited_module}|{solver_rules}|{improver_rules}".encode("utf-8")).hexdigest()[:10]
    return f"{arm}_r{step}_{edited_module}_{h}"


def create_initial_snapshot(solver_rules: str, improver_rules: str, arm: str = "S0") -> Snapshot:
    now = datetime.now(timezone.utc).isoformat()
    sid = _make_snapshot_id(arm, 0, "none", solver_rules, improver_rules)
    return Snapshot(
        snapshot_id=sid,
        parent_id=None,
        step=0,
        arm=arm,
        edited_module="none",
        solver_rules=solver_rules,
        improver_rules=improver_rules,
        diff="",
        created_at=now,
        note="Initial baseline snapshot S0",
    )


def apply_scoped_edit(
    parent: Snapshot,
    allowed_scope: Literal["solver", "improver"],
    new_solver_rules: str,
    new_improver_rules: str,
    arm: str,
    step: int,
    note: str = "",
) -> Snapshot:
    """Enforce FlashRSI-style edit-scope permissions (sigma) before creating a new immutable Snapshot."""
    solver_changed = new_solver_rules != parent.solver_rules
    improver_changed = new_improver_rules != parent.improver_rules

    if allowed_scope == "solver" and improver_changed:
        raise ScopeViolationError(
            "Edit-scope violation (sigma=solver): attempted to modify improver_rules during a solver step."
        )
    if allowed_scope == "improver" and solver_changed:
        raise ScopeViolationError(
            "Edit-scope violation (sigma=improver): attempted to modify solver_rules during an improver step."
        )

    if allowed_scope == "solver":
        diff = compute_unified_diff(parent.solver_rules, new_solver_rules, "solver_rules.md")
    else:
        diff = compute_unified_diff(parent.improver_rules, new_improver_rules, "improver_rules.md")

    sid = _make_snapshot_id(arm, step, allowed_scope, new_solver_rules, new_improver_rules)
    return Snapshot(
        snapshot_id=sid,
        parent_id=parent.snapshot_id,
        step=step,
        arm=arm,
        edited_module=allowed_scope,
        solver_rules=new_solver_rules,
        improver_rules=new_improver_rules,
        diff=diff,
        created_at=datetime.now(timezone.utc).isoformat(),
        note=note,
    )
