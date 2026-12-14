# Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents

[![GitHub stars](https://img.shields.io/github/stars/HKUST-KnowComp/MLEvolver?style=for-the-badge&logo=github&logoColor=white&color=a29bfe&label=GitHub%20stars)](https://github.com/HKUST-KnowComp/MLEvolver)
[![arXiv](https://img.shields.io/badge/arXiv-2611.28244-74b9ff?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.28244)
[![Python](https://img.shields.io/badge/Python-3.10%2B-0984e3?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Visitors](https://api.visitorbadge.io/api/visitors?path=https%3A%2F%2Fgithub.com%2FHKUST-KnowComp%2FMLEvolver&label=visitors&countColor=%23263759&style=for-the-badge&labelStyle=upper)](https://visitorbadge.io/status?path=https%3A%2F%2Fgithub.com%2FHKUST-KnowComp%2FMLEvolver)

<div align="center">
  
### 🧠 Can AI agents become better researchers through their own experience?

**KernelBench Level 3 (50 problems) • MLE-Bench Lite (22 competitions) • 100 attempts per task to evolve**

✨Revealing what an autoresearch agent should remember, retrieve, or forget after dozens of experiments✨

</div>

## 🚀 **TL;DR**

**MLEvolver** is a harness that uses **folding** to manage the agent's context and **deletion** to prune its skill library. Each performed best on average in its category. On every attempt the agent proposes, refines, or debugs a solution, then uses the feedback from each benchmark's verifier on the next attempt and accumulate lesson learnt in the skill library. The same evolution loop runs on [KernelBench](https://github.com/ScalingIntelligence/KernelBench) and [MLE-Bench](https://github.com/openai/mle-bench). Under a shared 100-attempt budget, MLEvolver outperformed AIDE and OpenEvolve on both benchmarks, with a **72.7% medal rate** on MLE-Bench Lite and a **94% fast₁ score** on KernelBench Level 3.

## 🎯 **Key Features**

- **Folding** (Context Management) keeps a short digest of each attempt and lets the agent reopen selected records in full
- **Deletion** (Skill Management) removes lessons the agent repeatedly skips. MLEvolver deletes a skill after 20 consecutive skips
- **Sequential Evolution** through proposing new solution, refining current solution and debugging previous wrong solution
- **Other policies evaluated but not incorporated in MLEvolver:** 
  - **Compaction** (Context Management) compresses older attempts into a rolling summary
  - **Merging** (Skill Management) consolidates similar lessons
  - **Promotion** (Skill Management) turns selected lessons into standing rules

## 🔬 **What We Found**

- **Folding led in all settings**, improving performance by up to 19.2% over a baseline that kept only recent attempts. Compaction reduced context use, with an average gain of 0.3%.
- **An unmanaged skill library already helped**, by 2.1% on average compared with an agent without skills. Deletion, merging, and promotion each improved on that library in every setting. **Deletion performed best** on average, with a 4.1% management gain.
- **MLE-Bench Lite:** 72.7% any-medal rate (16 of 22), against 59.1% for AIDE and 63.6% for OpenEvolve. The gold-medal rate was 45.5%, 42.9% higher than either baseline.
- **KernelBench Level 3:** 94% fast₁ (47 of 50), against 78% for AIDE and 70% for OpenEvolve. fast₂ was 62%, more than twice AIDE's rate and more than four times OpenEvolve's.

## 🏆 **Why It Matters**

Long-horizon autoresearch matters for solving a wide range of scientific tasks. In a autoresearch harness, both context management and accumulated insights are crucial. Our study demonstrates maintaining a compact context that still refers back to earlier attempts, and removing unnecessary skills, can improves performance.

## Framework

<div align="center">
  <figure>
    <img src="docs/figures/mlevolver-overview.png" alt="Framework" style="max-width: 100%; height: auto;">
    <br>
    <figcaption><em>Quick Overview of MLEvolver.</em></figcaption>
  </figure>
</div>

## 🔥 **News**

- **20 Nov 2026:**  The paper is released on [arXiv](https://arxiv.org/abs/2611.28244).

## 📋 Table of Contents

- [🚀 Get Started](#-get-started)
- [🏗️ Project Structure](#️-project-structure)
- [🔬 Key Components](#-key-components)
- [🧪 Run Experiments](#-run-experiments)
- [📈 Analyze Results](#-analyze-results)
- [Acknowledgments](#acknowledgments)
- [🌟 Citation](#-citation)
- [Contacts](#contacts)

## 🚀 Get Started

### 1. Install Dependencies

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the examples from the repository root. The first `uv run` creates the environment and installs the selected benchmark's dependencies from [uv.lock](uv.lock).

- `--extra kernelbench` includes PyTorch and the kernel build dependencies.
- `--extra mlebench` includes data preparation, grading, and common libraries for generated solutions.
- `--all-extras` installs both benchmarks.

### 2. Set Up API Keys

Copy [`.env.example`](.env.example) to `.env`. Set `LLM_PROVIDER`, `LLM_MODEL`, and the matching key.

| `LLM_PROVIDER` | Key | Model or endpoint |
| --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | Example model ID `gpt-5.2` |
| `openrouter` | `OPENROUTER_API_KEY` | Example model ID `openai/gpt-5.2` |
| `custom` | `LLM_API_KEY` | Set `LLM_BASE_URL` to an OpenAI-compatible URL including the API path, and use the model ID served there. |

- **API route** — Set `LLM_API` to `chat` or `responses` to override the model default.
- **Skill merging** — Set `EMBED_MODEL` for the `merging` preset. Use `EMBED_BASE_URL` and `EMBED_API_KEY` for a separate embedding service.

### 3. Quick Start

Run one iteration on GPU 0, then score the result.

```bash
uv run --extra kernelbench mlevolver kernelbench run --config folding --problems L1P3 --iterations 1 --gpu 0 --out runs/quick-start
uv run --extra kernelbench mlevolver kernelbench score runs/quick-start
```

## 🏗️ Project Structure

```text
├── configs/                              Harness presets
├── mlevolver/                            Agent loop, context and skill policies, and benchmark adapters
│   └── benchmarks/
│       ├── kernelbench/
│       │   ├── data/problems/            Reference architectures, grouped by level (20 Level 1, 20 Level 2, 50 Level 3)
│       │   ├── data/lists/               subset.csv (50 ablation problems) and level3.csv (all 50 Level 3 problems)
│       │   ├── data/prompts/             Task prompt templates (prompts.toml) and example kernels
│       │   ├── data/seeds/               Bundled seed kernels by level
│       │   └── data/gate_table.json      Correctness-gate labels for the ablation subset
│       └── mlebench/
│           ├── data/lists/               grid10.txt (10 ablation competitions) and lite22.txt (22 Lite competitions)
│           ├── data/seeds/               Bundled seed solutions for the 10 ablation competitions
│           └── data/thresholds.csv       Medal thresholds
├── mlebench/competitions/                MLE-Bench recipes fetched locally by the download script
├── scripts/                              Download and run helpers
└── docs/figures/                         Figures
```

## 🔬 Key Components

| Preset | Behavior |
| --- | --- |
| `baseline` | Keep the most recent attempts that fit the context window. |
| `folding` | Keep short summaries and retrieve full attempts as needed. |
| `compaction` | Keep a rolling summary of older attempts plus a recent tail. |
| `deletion` | Delete a skill after five consecutive iterations in which it is skipped. |
| `merging` | Merge similar skills using embeddings. |
| `promotion` | Promote selected skills to standing rules. |
| `no_skill` | Disable skill selection and writing. |
| `mlevolver` | Combine folding with deletion after 20 consecutive skips. |

## 🧪 Run Experiments

Choose a [preset](configs/) and a task list. The examples below run MLEvolver with **100 attempts per task**.

| Experiment           | `--config`                   | KernelBench `--problems`                      | MLE-Bench `--competitions`          |
| -------------------- | ---------------------------- | --------------------------------------------- | ----------------------------------- |
| MLEvolver evaluation | `mlevolver`                  | `level3` · all 50 Level 3 problems            | `lite22` · 22 Lite competitions     |
| Ablations            | e.g. `baseline` or `folding` | `subset` · 20 Level 1, 20 Level 2, 10 Level 3 | `grid10` · 10 selected competitions |

**Options for both benchmarks**

- `--out` sets a new or empty directory for each run.
- `--iterations N` sets the attempt budget per task. Ablations default to 50 on KernelBench and 100 on MLE-Bench.
- `--no-seed` skips the bundled starting solution. Use `--seed-set PATH` for custom seeds. Under that directory, use `levelN/<problem filename>` for KernelBench or `<competition ID>/solution.py` for MLE-Bench.

### KernelBench

```bash
uv run --extra kernelbench mlevolver kernelbench run --config mlevolver --problems level3 --gpu 0 --out runs/kernel-level3
```

- `--gpu 0` selects the GPU for both the PyTorch Eager reference and the generated kernels.
- `--problems` also accepts IDs such as `L1P3,L2P57` or a CSV with `level` and `problem_id` columns.
- `--reference-cache` reuses local reference timings across runs. By default, each run measures the reference on the selected GPU.

To compare two presets against the same reference, measure the subset once on an idle GPU and reuse the cache.

```bash
uv run --extra kernelbench mlevolver kernelbench reference --problems subset --gpu 0 --out refs/subset
uv run --extra kernelbench mlevolver kernelbench run --config baseline --problems subset --gpu 0 \
  --reference-cache refs/subset --out runs/kernel-baseline
uv run --extra kernelbench mlevolver kernelbench run --config folding --problems subset --gpu 0 \
  --reference-cache refs/subset --out runs/kernel-folding
```

### MLE-Bench

1. Set `KAGGLE_USERNAME` and `KAGGLE_KEY` in `.env` and accept the selected competitions' rules on Kaggle.
2. Run the [download script](scripts/download_mlebench.sh) once per task list to prepare the public training data and private grading split.
3. Use the same task list and data directory for the run.

```bash
uv run --extra mlebench bash scripts/download_mlebench.sh lite22 data
uv run --extra mlebench mlevolver mlebench run --config mlevolver --competitions lite22 --data-dir data --out runs/mle-lite
```

- `--competitions` and the script's first argument also accept comma-separated IDs or a file with one ID per line.
- `--data-dir` points to the directory passed as the script's second argument.
- `--run-timeout` sets the CPU time budget per solution in seconds (default 3,600).

## 📈 Analyze Results

Each row summarizes the **best valid solution found so far** for each task. By default, `score` reports every 5 iterations through the last recorded attempt. A 50-iteration run shows 5, 10, …, 50. A run ending at 52 also includes 52.

### KernelBench

```bash
uv run --extra kernelbench mlevolver kernelbench score runs/kernel-level3
uv run --extra kernelbench mlevolver kernelbench score runs/kernel-baseline runs/kernel-folding --every 10
```

For each problem, divide the PyTorch eager reference's median runtime by the fastest valid generated kernel's median runtime to get **speedup**. A 6 ms reference and a 2 ms kernel give a **3× speedup**.

| Column             | How to read it                                                                                              |
| ------------------ | ----------------------------------------------------------------------------------------------------------- |
| `n`                | Number of selected problems.                                                                                |
| `fast_0`           | Fraction with a valid and correct kernel.                                                                   |
| `fast_1`, `fast_2` | Fraction with speedup strictly above 1× or 2×, respectively.                                                |
| `geomean`          | Geometric mean of the best speedups over problems with a valid kernel. The JSON field is `geomean_speedup`. |

### MLE-Bench

```bash
uv run --extra mlebench mlevolver mlebench score runs/mle-lite
```

- `best_score` averages each trial's best valid submission in the competition's own metric. Trials without a valid submission are omitted from this column and contribute zero GNS.
- `gns` is the gold-normalized score. The baseline scores 0, the gold threshold scores 100, and results above gold can exceed 100.
- **Medal rate** is the share of competitions earning bronze or better. **Gold rate** counts only gold.
- Per-competition GNS averages across trials. Overall GNS weights medium-complexity tasks twice as much as low-complexity tasks. All Lite22 tasks have equal GNS weight.

### Inspect Individual Attempts

Both benchmarks accept `--every N` to change the reporting interval and `--json` for the full trajectory with per-task details. Use `--every 1` to see every iteration.

| File under `--out` | What to look for |
| --- | --- |
| `run_config.json` | Model, preset, task list, and iteration budget for the run. |
| `<task>/attempts.jsonl` | One record per attempt. Match the iteration number to the score report to inspect the code and evaluation. |
| `<task>/best_solution.py` | The best solution saved during the run. |
| `<task>/reference_timing.json` | KernelBench reference median in milliseconds and GPU details. |

## Acknowledgments

We test on the two benchmarks [KernelBench](https://github.com/ScalingIntelligence/KernelBench) and [MLE-Bench,](https://github.com/openai/mle-bench) and adapt their code for the evaluation. Thanks to both benchmark teams for making their work available.

## 🌟 Citation

If you use MLEvolver in your research, please cite our paper:

```bibtex
@misc{tam2026demystifyingautoresearchharnesscontext,
  title = {Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents},
  author = {Kelvin Kiu-Wai Tam and Newt Hue-Nam K. Nguyen and Tianshi Zheng and
            Yunxiang Mo and Weihan Li and Zhongwei Xie and Chiu Yeung Tang and
            Jui-Yu Ho and Yangqiu Song and Ginny Y. Wong and Simon See},
  year = {2026},
  eprint = {2611.28244},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2611.28244},
}
```

---

## Contacts

Kelvin Kiu-Wai Tam ([kwtamai@connect.ust.hk](mailto:kwtamai@connect.ust.hk))

Newt Hue-Nam K. Nguyen ([khnnguyen@connect.ust.hk](mailto:khnnguyen@connect.ust.hk))

Tianshi Zheng ([tzhengad@connect.ust.hk](mailto:tzhengad@connect.ust.hk))
