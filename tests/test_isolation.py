"""Unit tests for edit-scope isolation (sigma), sandbox timeout, and task oracle integrity."""
from __future__ import annotations

import pytest

from src.sandbox import run_pytest_sandbox
from src.snapshot import ScopeViolationError, apply_scoped_edit, create_initial_snapshot
from src.tasks import MECHANISMS, build_dev_stream, build_frozen_holdout


def test_edit_scope_sigma_enforcement():
    s0 = create_initial_snapshot("solver v0", "improver v0")
    s1 = apply_scoped_edit(s0, "solver", "solver v1", "improver v0", arm="test", step=1)
    assert s1.solver_rules == "solver v1"
    assert s1.improver_rules == "improver v0"
    assert "solver_rules.md" in s1.diff
    with pytest.raises(ScopeViolationError):
        apply_scoped_edit(s0, "solver", "solver v1", "improver HACKED", arm="test", step=1)
    i1 = apply_scoped_edit(s0, "improver", "solver v0", "improver v1", arm="test", step=1)
    assert i1.improver_rules == "improver v1"
    assert i1.solver_rules == "solver v0"
    with pytest.raises(ScopeViolationError):
        apply_scoped_edit(s0, "improver", "solver HACKED", "improver v1", arm="test", step=1)


def test_sandbox_timeout_protection():
    code = "def hang():\n    while True: pass\n"
    tests = "from solution import hang\ndef test_hang():\n    hang()\n"
    res = run_pytest_sandbox(code, tests, timeout_s=1.0)
    assert not res.passed
    assert res.timed_out


def test_frozen_holdout_oracles_all_pass():
    holdout = build_frozen_holdout(n_per_mechanism=5)
    assert len(holdout) == 20
    for task in holdout:
        res = run_pytest_sandbox(task.reference_code, task.test_code)
        assert res.passed, f"Oracle failed on {task.task_id}: {res.error_summary}"


def test_dev_stream_frequency_control():
    hi = build_dev_stream(p_target=0.8, target_mechanism=MECHANISMS[0], n_rounds=10, batch_size=10, stream_seed=42)
    lo = build_dev_stream(p_target=0.2, target_mechanism=MECHANISMS[0], n_rounds=10, batch_size=10, stream_seed=42)
    hi_rate = sum(t.mechanism == MECHANISMS[0] for r in hi for t in r) / 100.0
    lo_rate = sum(t.mechanism == MECHANISMS[0] for r in lo for t in r) / 100.0
    assert hi_rate > 0.65
    assert lo_rate < 0.35
