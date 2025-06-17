# AI‑Real‑Estate‑Agent

<p align="center">
  <img src="docs/logo/coop_hybrid.svg" width="280" alt="Coop‑Hybrid logo">
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![PyPI version](https://img.shields.io/pypi/v/coop‑hybrid.svg)](https://pypi.org/project/coop‑hybrid/)  

> **Coop‑Hybrid** – a bidirectional **R**einforcement‑Learning × **G**enetic‑Algorithm framework for **M**ulti‑**O**bjective optimisation (MOO).  
> 已在工业级推荐系统、工程设计优化等场景获得显著增益，并以 **MIT License** 完全开源。

---

## 目录 <!-- omit in toc -->
- [1. 项目愿景](#1-项目愿景)
- [2. Coop‑Hybrid : 关键特性](#2-coop‑hybrid-关键特性)
- [3. 安装与依赖](#3-安装与依赖)
- [4. 快速上手](#4-快速上手)
- [5. 复现论文实验](#5-复现论文实验)
  - [5.1 MovieLens 1M](#51-movielens1m)
  - [5.2 LastFM 音乐推荐](#52-lastfm-音乐推荐)
  - [5.3 参数敏感性分析](#53-参数敏感性分析)
- [6. 研究与扩展方向](#6-研究与扩展方向)
- [7. 引用](#7-引用)
- [8. 贡献指南](#8-贡献指南)
- [9. 许可证](#9-许可证)

---

## 1. 项目愿景
现实场景往往同时存在**多个相互冲突的目标**（例如精准度 vs. 多样性、收益 vs. 风险）。  
传统单目标或加权求和方法在目标非凸或权重多变时难以给出满意方案。**Coop‑Hybrid** 通过 **RL × GA 双向协同** + **自适应偏好迁移** 有效刻画完整 Pareto 前沿，为不同权重配置即时返回高质量折衷解。

---

## 2. Coop‑Hybrid : 关键特性
| 类别 | 亮点 | 价值 |
|------|------|------|
| **双向协同** | RL 与 GA 共享经验池；优良个体 ⇄ 价值函数互换 | **兼顾全局探索与局部收敛** |
| **条件策略网络** | 用户权重作为网络条件输入 | **一模多用**，权重切换零冷启动 |
| **非凸 MOO 适配** | 不依赖凸性假设，能补全加权法遗漏的前沿段 | **找到更多关键折衷解** |
| **模块化设计** | 环境、进化算子、编码器皆可热插拔 | 快速迁移到 **推荐 / 资源调度 / 设计优化** 等新任务 |
| **GPU‑Ready** | PyTorch 2.x & CUDA 12.1 | 单卡亦可流畅运行实验 |

<details>
<summary><strong>框架结构示意</strong>（点击展开）</summary>

```text
                ┌───────────────────────────┐
                │    Environment / Task     │
                └──────────┬────────────────┘
                           │   (state, reward_vector)
                ┌──────────▼──────────┐
 RL Agent       │  Conditional Policy │◄────────────┐
  (DQN/PPO/…)   └──────────┬──────────┘             │ shared
                           │  experience (s,a,r,s') │ replay
                ┌──────────▼──────────┐             │
 GA Population  │  Variation + Select │─────────────┘
 (crossover…)   └─────────────────────┘  elite solutions↺
