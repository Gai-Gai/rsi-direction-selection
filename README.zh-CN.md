<h1 align="center">RSI Direction Selection</h1>

<p align="center"><i>递归自我改进（RSI）中“改求解器 vs 改改进器”投入顺序的成对反事实对照实验框架。</i></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/LLM-DeepSeek%20API-4D6BFE?style=for-the-badge" alt="DeepSeek API">
  <img src="https://img.shields.io/badge/Status-Pilot%20Completed-0E9B9B?style=for-the-badge" alt="Pilot Completed">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <a href="#overview">项目简介</a> &nbsp;/&nbsp;
  <a href="#design">实验设计</a> &nbsp;/&nbsp;
  <a href="#results">试跑结果</a> &nbsp;/&nbsp;
  <a href="#structure">目录结构</a> &nbsp;/&nbsp;
  <a href="#quick-start">快速开始</a> &nbsp;/&nbsp;
  <a href="#notes">补充说明</a>
</p>

---

<a id="overview"></a>
## 项目简介

在智能体递归自我改进（Recursive Self-Improvement, RSI）中，当可用算力预算有限时，智能体面临一个核心的**方向选择问题**：应该先把预算花在修改**求解器（Solver）**以立刻提升解题能力，还是先修改**改进器（Improver）**以提升后续迭代的改写质量？

本仓库提供一套轻量、可复现的成对轨迹实验框架，用于回答：

> 在固定 Token 预算 $b$ 下，先改 **Solver** 还是先改 **Improver** 更优？随着预算 $b$ 与错误复现频率 $p$ 的变化，两者之间是否存在清晰的**优势翻转边界**？

<a id="design"></a>
## 实验设计

- **严格的双模块编辑隔离（$\sigma$）**：智能体规则拆分为两个独立可编辑模块（`harness_init/solver_rules.md` 与 `harness_init/improver_rules.md`）。每次修改生成不可变版本化快照 `Snapshot`（含 `parent_id` 与 `unified_diff`），若越权修改未授权模块，`apply_scoped_edit` 直接抛出 `ScopeViolationError`。
- **三臂成对反事实对照**：从完全相同的初始快照 `S0` 与开发任务流出发，在同一种子下对比三条策略臂：
  - `Solver-First`：先改 `solver`，随后交替（`S → I → S → I`）
  - `Improver-First`：先改 `improver`，随后交替（`I → S → I → S`）
  - `Solver-Only`：每轮仅改 `solver`
- **可控错误复现频率（$p$）**：程序化生成四类边界错误机制的 Python 编程任务（`interval_boundary`、`state_mutation`、`numeric_precision`、`parser_escape`），每题配备已验证的参考实现与独立 `pytest` 沙箱。开发流支持精确控制目标错误复现频率 $p \in \{0.2, 0.8\}$，并在严格冻结的 Holdout 集上评估。
- **Target / Worker 分账与硬预算熔断**：分别统计 Target（解题调用）与 Worker（改写规则调用）的输入/输出/缓存命中 Token，并在 `src/config.py` 内置人民币硬预算熔断机制。

<a id="results"></a>
## 试跑结果

![Pilot Curves](results/pilot_curves.png)

成对试跑共完成 **3 组配对实验**（$p = 0.2$ 两组、$p = 0.8$ 一组），第四组运行途中触发硬预算熔断而停止。基线 `S0` 在冻结 Holdout 上通过 **11/20 = 55.0%**（`interval_boundary` 5/5、`state_mutation` 0/5、`numeric_precision` 1/5、`parser_escape` 5/5）。

| 设置 | 轮次 | `Solver-First` | `Improver-First` | `Solver-Only` | $\Delta(\text{IF}-\text{SF})$ [95% Boot CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| $p = 0.2$（$n = 2$） | R0 | 55.0% | 55.0% | 55.0% | +0.0pp [+0.0, +0.0] |
| | R2 | 55.0% | 52.5% | 55.0% | -2.5pp [-5.0, +0.0] |
| | R3 | 60.0% | 52.5% | 60.0% | -7.5pp [-10.0, -5.0] |
| | R4 | 60.0% | 57.5% | 57.5% | -2.5pp [-5.0, +0.0] |
| $p = 0.8$（$n = 1$） | R0–R2 | 55.0% | 55.0% | 55.0% | +0.0pp |
| | R3 | 60.0% | 55.0% | **40.0%** | -5.0pp |
| | R4 | 60.0% | 55.0% | 60.0% | -5.0pp |

| 算力与花费（试跑） | 调用次数 | Token | 占比 | 花费 |
| --- | ---: | ---: | ---: | ---: |
| Target（解题执行） | 628 | 1,603,229 | 88.2% | ¥4.00 |
| Worker（规则改写） | 100 | 215,137 | 11.8% | ¥0.45 |
| 前期难度校准 | – | – | – | ¥0.36 |
| **合计** | 728 | **1,818,366** | 100% | **¥4.81** |

**结论要点**

- 在 4 轮预算内，`Improver-First` 始终没有反超 `Solver-First`（$\Delta \in [-7.5, 0.0]\text{pp}$），说明短程预算下先改改进器存在真实的机会成本。由于样本小（$n \le 2$）、轮次短，这只是试跑证据，尚不能用来判定是否存在优势翻转。
- `Solver-Only` 出现非单调漂移（$p = 0.8$ 时 55% → 40% → 60%；`numeric_precision` 目标类 1/5 → 3/5 → 1/5），与“在小开发批次上接受的 solver 修改导致 Holdout 上其他机制回退”的现象一致。

完整论文初稿见 [`paper/main.tex`](paper/main.tex)。

<a id="structure"></a>
## 目录结构

```text
.
├── harness_init/
│   ├── solver_rules.md        # 初始 S0 求解器规则
│   └── improver_rules.md      # 初始 S0 改进器规则
├── src/
│   ├── config.py              # DeepSeek API 配置、计价与硬预算熔断
│   ├── llm_client.py          # OpenAI 兼容 DeepSeek 客户端与 Target/Worker 计费追踪
│   ├── snapshot.py            # 不可变 Snapshot 与严格编辑域（sigma）校验
│   ├── sandbox.py             # 带超时保护的独立 pytest 子进程沙箱
│   ├── tasks.py               # 四类错误机制程序化题库与 dev/holdout 构建器
│   ├── harness.py             # 求解执行与受限编辑域的改进循环
│   └── experiment.py          # S0 难度校准与三臂成对试跑主入口
├── tests/
│   └── test_isolation.py      # 隔离约束、沙箱超时、参考答案与 p 值控制单元测试
├── analysis.py                # 成对统计、Bootstrap 95% 置信区间与 results/pilot_curves.png
├── paper/
│   ├── main.tex               # arXiv 格式 LaTeX 论文初稿（可直接上传 Overleaf）
│   ├── references.bib         # 已核对的 BibTeX 参考文献
│   └── pilot_curves.png       # 论文中使用的曲线图
├── results/                   # 校准记录、不可变快照与试跑输出
│   ├── calibration.json
│   ├── pilot_runs.json
│   ├── summary_stats.json
│   ├── snapshots/
│   └── pilot_curves.png
├── requirements.txt
└── .gitignore                 # 忽略 .env、.venv 与缓存文件
```

<a id="quick-start"></a>
## 快速开始

### 1. 安装依赖（Python 3.11+）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置 DeepSeek API Key

请勿将 `.env` 提交到 Git：

```bash
cat <<'ENV' > .env
DEEPSEEK_API_KEY=your_deepseek_api_key_here
ENV
chmod 600 .env
```

### 3. 运行单元测试

验证 $\sigma$ 编辑隔离、沙箱超时保护、参考答案正确性与复现频率控制：

```bash
PYTHONPATH=. pytest -v tests/test_isolation.py
```

### 4. 运行 S0 难度校准

在 20 题冻结 Holdout 集上评估基线 `S0`：

```bash
PYTHONPATH=. python3 -m src.experiment --mode calibrate
```

### 5. 运行三臂成对试跑

```bash
PYTHONPATH=. python3 -m src.experiment --mode pilot --seeds 3
```

### 6. 计算成对统计并绘制曲线

```bash
PYTHONPATH=. python3 analysis.py
```

<a id="notes"></a>
## 补充说明

- 模型与采样默认参数位于 `src/config.py`（`deepseek-chat`、`target_temperature=0.0`、`worker_temperature=0.2`）。
- Holdout 评测集全程严格冻结，开发迭代阶段绝不向 Worker 暴露。
- 试跑曲线与实测对比表见[试跑结果](#results)，论文初稿位于 `paper/`。
