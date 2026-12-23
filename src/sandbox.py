"""Isolated subprocess pytest sandbox with timeout protection."""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from src.config import SANDBOX_TIMEOUT_S


@dataclass
class SandboxResult:
    passed: bool
    n_passed: int
    n_failed: int
    timed_out: bool
    error_summary: str
    raw_output: str


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fences, or return raw text if no fences."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick the longest block (usually the full solution)
        return max(blocks, key=len).strip() + "\n"
    return text.strip() + "\n"


def run_pytest_sandbox(
    solution_code: str,
    test_code: str,
    timeout_s: float = SANDBOX_TIMEOUT_S,
) -> SandboxResult:
    """Run pytest in an isolated temp directory with subprocess timeout."""
    with tempfile.TemporaryDirectory(prefix="rsi_sbx_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "solution.py").write_text(solution_code, encoding="utf-8")
        (tmp / "test_solution.py").write_text(test_code, encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "--no-header",
            "test_solution.py",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            passed = proc.returncode == 0
            n_passed, n_failed = _parse_pytest_counts(out, passed)
            summary = _summarize_failure(out) if not passed else "ALL_PASSED"
            return SandboxResult(
                passed=passed,
                n_passed=n_passed,
                n_failed=n_failed,
                timed_out=False,
                error_summary=summary,
                raw_output=out[:2500],
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                passed=False,
                n_passed=0,
                n_failed=1,
                timed_out=True,
                error_summary=f"TIMEOUT after {timeout_s}s",
                raw_output=f"TIMEOUT after {timeout_s}s",
            )


def _parse_pytest_counts(output: str, passed: bool) -> tuple[int, int]:
    m_pass = re.search(r"(\d+)\s+passed", output)
    m_fail = re.search(r"(\d+)\s+failed", output)
    m_err = re.search(r"(\d+)\s+error", output)
    n_p = int(m_pass.group(1)) if m_pass else 0
    n_f = (int(m_fail.group(1)) if m_fail else 0) + (int(m_err.group(1)) if m_err else 0)
    if not passed and n_f == 0:
        n_f = 1
    return n_p, n_f


def _summarize_failure(output: str) -> str:
    lines = [ln for ln in output.splitlines() if ln.strip()]
    # Keep concise failure lines for Worker diagnosis
    picked = [
        ln for ln in lines
        if ln.startswith(("FAILED", "E ", "AssertionError", "TypeError", "ValueError", "KeyError", "IndexError", "SyntaxError", "AttributeError"))
    ]
    if not picked:
        picked = lines[-8:]
    return "\n".join(picked[:12])[:900]
