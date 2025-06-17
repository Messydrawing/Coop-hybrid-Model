````markdown
# AI-Real-Estate-Agent

<p align="center">
  <img src="docs/logo/coop_hybrid.svg" width="280" alt="Coop-Hybrid logo">
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)  
[![Python 3.12](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)  
[![PyPI version](https://img.shields.io/pypi/v/coop-hybrid.svg)](https://pypi.org/project/coop-hybrid/)  

> **Coop-Hybrid** – a bidirectional **RL × GA** framework for **Multi-Objective Optimisation**.  
> 已在工业级推荐系统、工程设计优化等场景获得显著增益，项目以 **MIT License** 完全开源。

---

## 目录
- [1. 项目愿景](#1-项目愿景)  
- [2. Coop-Hybrid : 关键特性](#2-coop-hybrid-关键特性)  
- [3. 安装与依赖](#3-安装与依赖)  
- [4. 快速上手](#4-快速上手)  
- [5. 复现论文实验](#5-复现论文实验)  
  - [5.1 MovieLens 1M](#51-movielens1m)  
  - [5.2 LastFM 音乐推荐](#52-lastfm-音乐推荐)  
  - [5.3 参数敏感性分析](#53-参数敏感性分析)  
- [6. 研究与扩展方向](#6-研究与扩展方向)  
- [7. 引用](#7-引用)  
- [8. 贡献指南](#8-贡献指南)  
- [9. 许可证](#9-许可证)  

---

## 1. 项目愿景
现实场景往往同时存在**多个相互冲突的目标**（如精准度 vs. 多样性、收益 vs. 风险）。  
传统单目标或加权求和方法在目标非凸或权重多变时难以给出满意方案。  
**Coop-Hybrid** 通过 **RL × GA 双向协同** 和 **自适应偏好迁移**，刻画完整 Pareto 前沿，为不同权重配置即时返回高质量折衷解。

---

## 2. Coop-Hybrid : 关键特性

| 类别               | 亮点                                    | 价值                                 |
|--------------------|-----------------------------------------|--------------------------------------|
| **双向协同**       | RL 与 GA 共享经验池；优良个体 ⇄ 价值函数互换 | **兼顾全局探索与局部收敛**           |
| **条件策略网络**   | 用户权重作为网络条件输入                | **一模多用**，权重切换零冷启动       |
| **非凸 MOO 适配**  | 不依赖凸性假设，补全加权法遗漏的前沿段     | **发现更多关键折衷解**               |
| **模块化设计**     | 环境、进化算子、编码器可热插拔           | 快速迁移至 **推荐 / 调度 / 设计优化** |
| **GPU-Ready**      | PyTorch 2.x & CUDA 12.1                 | 单卡亦可流畅运行大型实验             |

<details>
<summary><strong>框架结构示意</strong>（点击展开）</summary>

```text
                ┌───────────────────────────┐
                │    Environment / Task     │
                └──────────┬────────────────┘
                           │   (state, reward_vector)
                ┌──────────▼──────────┐
 RL Agent       │  Conditional Policy │◄────────────┐
  (DQN/PPO/…)   └──────────┬──────────┘             │ shared
                           │  experience (s,a,r,s') │ replay
                ┌──────────▼──────────┐             │
 GA Population  │  Variation + Select │─────────────┘
 (crossover…)   └─────────────────────┘  elite solutions↺
````

</details>

---

## 3. 安装与依赖

> **推荐**：使用 **Miniconda** 创建隔离环境

```bash
conda create -n coop-hybrid python=3.12
conda activate coop-hybrid
conda install pytorch=2.5.1 torchvision cudatoolkit=12.1 -c pytorch -c nvidia
pip install -r requirements.txt
```

> **CPU-only**：省略 `cudatoolkit` 并安装 `pytorch-cpu`。

---

## 4. 快速上手

```bash
git clone https://github.com/yourname/AI-Real-Estate-Agent.git
cd AI-Real-Estate-Agent

# 运行 toy 环境示例（200 episodes）
python -m coop_hybrid.quickstart --episodes 200
```

程序会打印 **HV / IGD / MAP** 等指标，并将最优解集保存到 `results/`。

---

## 5. 复现论文实验

### 5.1 MovieLens 1M

```bash
python -m industrial_ml.main \
  --mode hybrid \
  --data ml-1m/ml-1m \
  --n_users 100 \
  --topk 10 \
  --workers 4 \
  --seed 42
```

可选 `--mode {nsga,rnsga3,gbea,moead}` 与基线对比。

### 5.2 LastFM 音乐推荐

```bash
python -m industrial_music.main \
  --algo coop \
  --data industrial-music \
  --n_users 80 \
  --use-gnn
```

`--algo` 支持 `nsga2 / rl / moead` 等多种基线。

### 5.3 参数敏感性分析

```bash
python -m industrial_ml.hyperparam_search \
  --data ml-1m/ml-1m \
  --strategy grid \
  --output search_results.txt
```

结果保存在根目录，并自动生成趋势图至 `figs/`。

---

## 6. 研究与扩展方向

1. **经验共享调度**：动态调节 GA→RL / RL→GA 信息流强度
2. **理论收敛性分析**：高维目标空间的效率与边界
3. **多智能体扩展**：分布式 RL + 群体优化
4. **在线偏好追踪**：秒级响应实时权重漂移
5. **新进化算子插件**：ES、MOPSO、DE 等一键接入

欢迎提出 Issue 或 PR，一起探索新边界 🚀

---

## 7. 引用

若使用本项目，请在论文或报告中引用：

```bibtex
@misc{coop-hybrid2025,
  title   = {Coop-Hybrid: Bidirectional RL-GA Framework for Multi-Objective Optimisation},
  author  = {Anonymous et al.},
  year    = {2025},
  url     = {https://github.com/yourname/AI-Real-Estate-Agent}
}
```

---

## 8. 贡献指南

1. **Fork → Commit → Pull Request**
2. 代码风格：`black==24.4`, `ruff==0.4`
3. 新增模块请附单元测试 (`pytest`)
4. PR 经 `pre-commit` 检查通过后方可合并

---

## 9. 许可证

本项目采用 **MIT License**，详见 [LICENSE](LICENSE)。

> © 2025 AI-Real-Estate-Agent Contributors

```
```
