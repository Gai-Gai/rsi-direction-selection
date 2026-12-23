<h1 align="center">RSI Direction Selection</h1>

<p align="center"><i>Paired-trajectory counterfactual experiments on solver-vs-improver allocation order in Recursive Self-Improvement.</i></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/LLM-DeepSeek%20API-4D6BFE?style=for-the-badge" alt="DeepSeek API">
  <img src="https://img.shields.io/badge/Status-Pilot%20Completed-0E9B9B?style=for-the-badge" alt="Pilot Completed">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;/&nbsp;
  <a href="#design">Experimental Design</a> &nbsp;/&nbsp;
  <a href="#results">Pilot Results</a> &nbsp;/&nbsp;
  <a href="#structure">Repository Structure</a> &nbsp;/&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;/&nbsp;
  <a href="#notes">Notes</a>
</p>

---

<a id="overview"></a>
## Overview

In Recursive Self-Improvement (RSI), an agent can spend finite compute editing either its **task solver** (improving immediate task performance) or its **self-improver** (improving how future edits are proposed and selected).

This repository implements a lightweight, reproducible paired-trajectory harness to answer a concrete question:

> Under a fixed token budget $b$, should an agent first invest in editing its **solver** rules or its **improver** rules, and does the winning order reverse as budget $b$ and recurring error frequency $p$ increase?

<a id="design"></a>
## Experimental Design

- **Strict Dual-Module Isolation ($\sigma$)**: The agent harness is separated into two independently editable rule modules (`harness_init/solver_rules.md` and `harness_init/improver_rules.md`). Every update creates an immutable versioned `Snapshot` with `parent_id` and `unified_diff`, and `apply_scoped_edit` raises `ScopeViolationError` if an edit touches the disallowed module.
- **Paired Counterfactual Arms**: Starting from the exact same baseline snapshot `S0` and development task stream, three arms are evaluated head-to-head:
  - `Solver-First`: edits `solver` first, then alternates (`S → I → S → I`)
  - `Improver-First`: edits `improver` first, then alternates (`I → S → I → S`)
  - `Solver-Only`: edits only `solver` at every round
- **Controllable Error Recurrence ($p$)**: Procedural Python coding tasks across four edge-case mechanisms (`interval_boundary`, `state_mutation`, `numeric_precision`, `parser_escape`), each paired with a verified reference oracle and an isolated `pytest` sandbox. Development streams control target error recurrence $p \in \{0.2, 0.8\}$, evaluated on a strictly frozen holdout set.
- **Separate Target/Worker Accounting & Hard Budget Cap**: Tracks Target (task execution) and Worker (harness editing) prompt/completion/cache-hit tokens separately, with a hard CNY budget circuit breaker in `src/config.py`.

<a id="results"></a>
## Pilot Results

![Pilot Curves](results/pilot_curves.png)

The paired pilot completed **3 paired runs** (2 at $p = 0.2$, 1 at $p = 0.8$) before the hard budget breaker stopped it during the fourth run. Baseline `S0` solves **11/20 = 55.0%** of the frozen holdout (`interval_boundary` 5/5, `state_mutation` 0/5, `numeric_precision` 1/5, `parser_escape` 5/5).

| Setting | Round | `Solver-First` | `Improver-First` | `Solver-Only` | $\Delta(\text{IF}-\text{SF})$ [95% Boot CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| $p = 0.2$ ($n = 2$) | R0 | 55.0% | 55.0% | 55.0% | +0.0pp [+0.0, +0.0] |
| | R2 | 55.0% | 52.5% | 55.0% | -2.5pp [-5.0, +0.0] |
| | R3 | 60.0% | 52.5% | 60.0% | -7.5pp [-10.0, -5.0] |
| | R4 | 60.0% | 57.5% | 57.5% | -2.5pp [-5.0, +0.0] |
| $p = 0.8$ ($n = 1$) | R0–R2 | 55.0% | 55.0% | 55.0% | +0.0pp |
| | R3 | 60.0% | 55.0% | **40.0%** | -5.0pp |
| | R4 | 60.0% | 55.0% | 60.0% | -5.0pp |

| Compute & cost (pilot) | Calls | Tokens | Share | Cost |
| --- | ---: | ---: | ---: | ---: |
| Target (task execution) | 628 | 1,603,229 | 88.2% | ¥4.00 |
| Worker (harness editing) | 100 | 215,137 | 11.8% | ¥0.45 |
| Calibration (prior) | – | – | – | ¥0.36 |
| **Total** | 728 | **1,818,366** | 100% | **¥4.81** |

**Takeaways**

- Within 4 rounds, `Improver-First` never overtook `Solver-First` ($\Delta \in [-7.5, 0.0]\text{pp}$), which points to a real short-horizon opportunity cost of editing the improver first. The sample is small ($n \le 2$) and the horizon short, so this is pilot evidence, not a confirmed reversal test.
- `Solver-Only` drifted non-monotonically (55% → 40% → 60% at $p = 0.8$; target mechanism 1/5 → 3/5 → 1/5 on `numeric_precision`), consistent with solver edits accepted on small development batches regressing other mechanisms on the holdout.

The full write-up is in [`paper/main.tex`](paper/main.tex).

<a id="structure"></a>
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
├── analysis.py                # Paired statistics, bootstrap 95% CI, and results/pilot_curves.png
├── paper/
│   ├── main.tex               # arXiv-style LaTeX paper draft (Overleaf-ready)
│   ├── references.bib         # Verified BibTeX references
│   └── pilot_curves.png       # Figure used in the paper
├── results/                   # Calibration logs, immutable snapshots, and pilot outputs
│   ├── calibration.json
│   ├── pilot_runs.json
│   ├── summary_stats.json
│   ├── snapshots/
│   └── pilot_curves.png
├── requirements.txt
└── .gitignore                 # Excludes .env, .venv, caches
```

<a id="quick-start"></a>
## Quick Start

### 1. Install dependencies (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure DeepSeek API key

Never commit `.env` to Git:

```bash
cat <<'ENV' > .env
DEEPSEEK_API_KEY=your_deepseek_api_key_here
ENV
chmod 600 .env
```

### 3. Run unit tests

Verifies $\sigma$-scope isolation, sandbox timeout, reference oracles, and recurrence control:

```bash
PYTHONPATH=. pytest -v tests/test_isolation.py
```

### 4. Run S0 difficulty calibration

Evaluates baseline `S0` on the 20-task frozen holdout set:

```bash
PYTHONPATH=. python3 -m src.experiment --mode calibrate
```

### 5. Run the 3-arm paired pilot

```bash
PYTHONPATH=. python3 -m src.experiment --mode pilot --seeds 3
```

### 6. Compute paired statistics and plot curves

```bash
PYTHONPATH=. python3 analysis.py
```

<a id="notes"></a>
## Notes

- Model and decoding defaults live in `src/config.py` (`deepseek-chat`, `target_temperature=0.0`, `worker_temperature=0.2`).
- Holdout tasks are strictly frozen and never exposed to the Worker during development rounds.
- The pilot curves and empirical tables are reported in [Pilot Results](#results); the paper draft lives in `paper/`.
