# RSI Direction Selection

Controlled paired-trajectory experiments studying **allocation order under a finite compute budget** in Recursive Self-Improvement (RSI) for agent harnesses:

> Under a fixed token budget $b$, should an agent first invest in editing its **solver** rules or its **improver** rules, and does the winning order reverse as budget $b$ and recurring error frequency $p$ increase?

## Experimental Design

- **Strict Dual-Module Isolation ($\sigma$)**: The agent harness is split into two independently editable rule modules (`harness_init/solver_rules.md` and `harness_init/improver_rules.md`). Every update produces an immutable versioned `Snapshot` with `parent_id` and `unified_diff`, and `apply_scoped_edit` raises `ScopeViolationError` if a step touches the disallowed module.
- **Paired Counterfactual Arms**: Starting from the exact same baseline snapshot `S0` and development task stream, three arms are compared:
  - `Solver-First`: edits `solver` first, then alternates (`S → I → S → I`)
  - `Improver-First`: edits `improver` first, then alternates (`I → S → I → S`)
  - `Solver-Only`: edits only `solver` at every round
- **Controllable Error Recurrence ($p$)**: Procedural Python coding tasks across four edge-case mechanisms (`interval_boundary`, `state_mutation`, `numeric_precision`, `parser_escape`), each paired with a verified reference oracle and an isolated `pytest` sandbox. Development streams control target error recurrence $p \in \{0.2, 0.8\}$, evaluated on a strictly frozen holdout set.
- **Separate Target/Worker Accounting & Hard Budget Cap**: Tracks Target (task execution) and Worker (harness editing) prompt/completion/cache-hit tokens separately, with a hard CNY budget circuit breaker in `src/config.py`.

## Repository Structure

```text
.
├── harness_init/
│   ├── solver_rules.md        # Baseline S0 solver rules
│   └── improver_rules.md      # Baseline S0 improver rules
├── src/
│   ├── config.py              # DeepSeek API config, pricing, and hard budget cap
│   ├── llm_client.py          # OpenAI-compatible DeepSeek client + Target/Worker tracker
│   ├── snapshot.py            # Immutable Snapshot + strict edit-scope (sigma) enforcement
│   ├── sandbox.py             # Isolated pytest subprocess runner with timeout protection
│   ├── tasks.py               # 4-mechanism procedural coding benchmark & dev/holdout builders
│   ├── harness.py             # Solver execution and scoped Worker improvement loop
│   └── experiment.py          # Calibration and 3-arm paired pilot runner
├── tests/
│   └── test_isolation.py      # Unit tests for edit-scope isolation, sandbox, oracles, and p-control
├── results/                   # Calibration logs, immutable snapshots, and pilot outputs
├── requirements.txt
└── .gitignore                 # Excludes .env, .venv, caches
```

## Quick Start

1. **Install dependencies** (Python 3.11+):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Configure DeepSeek API key** (never commit `.env`):

```bash
cat <<'ENV' > .env
DEEPSEEK_API_KEY=your_deepseek_api_key_here
ENV
chmod 600 .env
```

3. **Run unit tests** (verifies $\sigma$-scope isolation, sandbox timeout, reference oracles, and recurrence control):

```bash
PYTHONPATH=. pytest -v tests/test_isolation.py
```

4. **Run S0 difficulty calibration** (evaluates baseline `S0` on the 20-task frozen holdout):

```bash
PYTHONPATH=. python3 -m src.experiment --mode calibrate
```

5. **Run the 3-arm paired pilot**:

```bash
PYTHONPATH=. python3 -m src.experiment --mode pilot --seeds 3
```

## Notes

- Model & decoding defaults live in `src/config.py` (`deepseek-chat`, `target_temperature=0.0`, `worker_temperature=0.2`).
- Holdout tasks are strictly frozen and never exposed to the Worker during development rounds.
