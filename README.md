# Pathways

**Open-Weight Lightweight Reasoning & Agentic Models by OperatingAI**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Current%20Release-Pathways%201.0-brightgreen.svg)](#model-lineup--roadmap)
[![Base](https://img.shields.io/badge/Architecture-Gemma%204%20E4B-informational.svg)](#architecture-design)
[![Runtime](https://img.shields.io/badge/Runtime-Ollama%20%7C%20GGUF-black.svg)](#quick-start)

**Pathways** 是由 **OperatingAI** 研发的轻量化开源语言模型系列，专为消费级单卡本地部署（8GB VRAM + 32GB RAM）设计。

在端侧 Agent 与自动化工作流场景中，通用小模型往往面临“推理深度不足、复杂 JSON 易崩坏、回复冗余”三大痛点。Pathways 系列通过**原生思考通道保留**、**高约束结构化输出对齐**以及**渐进式能力演进路线**，在 4B 参数量级下实现可落地的本地推理与工具编排能力。

---

## 模型矩阵与演进路线（Model Lineup & Roadmap）

Pathways 系列采用“同源底座、分阶专精”的迭代策略，覆盖从通用轻量到深度推理、高速双模切换的不同算力与延迟需求：

| 模型版本 | 定位与核心特性 | 思考机制 | 底座 / 继承路径 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **Pathways 1.0** | 系列基准版，兼顾通用对话与高可靠 JSON 输出 | 原生思维链（基础） | Gemma 4 E4B | **已开源** |
| **Pathways 1.0 Sol** | 推理增强版，专攻复杂编程、多步数学与 Agent 规划 | **Medium** 精炼深度推理 | 基于 Pathways 1.0 增量微调 | 训练中 |
| **Pathways 1.0 Flash** | 低延迟双模版，支持零思考秒回与压缩推理动态切换 | **Instant / Thinking** 双模式 | 基于 Pathways 1.0 增量微调 | 规划中 |

### 架构演进规划
* **Pathways 1.0（基准底座）**：全链路基于本地部署的 `Gemma 4 26B A4B` 教师模型完成知识蒸馏与清洗，确立系列的基础人设边界、原生思考标签格式与严格 Schema 输出规范。
* **Pathways 1.0 Sol（深度推理分支）**：在 `1.0` 适配器权重基础上引入高密度逻辑、算法排障与多依赖工具调用语料进行增量微调，强化模型在长链路推演中的稳定性与自我校验能力。
* **Pathways 1.0 Flash（双模高速分支）**：引入思维链压缩（CoT Compression）与思考开关双轨训练，使同一 4B 模型既能在 `Instant` 模式下跳过思考实现毫秒级首字响应，也能在 `Thinking` 模式下输出去冗余的高效推理链。

---

## 核心技术特性

* **原生思考通道兼容**：完整保留 Gemma 4 原生 `thought` 渲染模板，导出为 GGUF 后可被 Ollama 原生解析，支持推理过程与最终输出分离。
* **面向 Agent 的结构化输出**：针对多步工具调用与自动化流水线（如 ClawX 协议）专项对齐，显著降低深层嵌套 JSON 的语法与字段幻觉率。
* **零套话工程交互风格**：剔除冗余寒暄与模板化免责声明，直接输出有效结论与可执行代码。
* **单卡低显存可复现流水线**：基于 Unsloth 4-bit QLoRA 与冻结嵌入层主存卸载策略，可在 8GB 显存移动显卡（如 RTX 5070 Laptop）上独立完成微调与 `Q4_K_M` 量化打包。

---

## 快速开始（Pathways 1.0）

### 1. 获取模型权重
目前首发版本 **Pathways 1.0** 的量化权重（`pathways-1.0.Q4_K_M.gguf`，约 5.2 GB）与 LoRA 适配器已开放下载：
* **ModelScope（魔搭社区）**：`[待补充你的魔搭模型链接]`
* **Hugging Face**：`[待补充你的 Hugging Face 链接]`
* **LoRA 适配器权重**：前往本仓库 [Releases](https://github.com/oak90ghp/Pathways/releases) 下载对应版本的 `adapter` 压缩包。

### 2. 通过 Ollama 注册运行
将下载好的 `pathways-1.0.Q4_K_M.gguf` 放入仓库根目录，确保本机已安装 [Ollama](https://ollama.com/) 后执行：

```bash
ollama create pathways:1.0 -f Modelfile
ollama run pathways:1.0
```

### 3. 本地 API 调用示例
```bash
curl http://localhost:11434/api/chat -d '{
  "model": "pathways:1.0",
  "messages": [
    { "role": "user", "content": "用 Python 实现一个带超时控制的异步端口扫描器，仅输出代码。" }
  ],
  "stream": false
}'
```

---

## 仓库结构与本地复现

当前主分支包含 **Pathways 1.0** 的完整蒸馏、训练与部署代码（后续 `Sol` 与 `Flash` 版本发布后将按版本目录归档维护）：

```text
Pathways/
├── config.py               # 蒸馏与微调全局超参数配置
├── distill_pipeline.py     # 基于本地 Gemma 4 26B A4B 的数据蒸馏与清洗脚本
├── train_pathways.py       # Unsloth 4-bit QLoRA 微调与 GGUF 量化导出脚本
├── run_local.ps1           # Windows + WSL2 内存调度、打包与 Ollama 验收脚本
├── Modelfile               # Ollama 模型定义与系统提示词配置
├── pathways_train.jsonl    # 清洗后的训练语料集
├── requirements.txt        # Python 依赖清单
└── README.md
```

### 环境准备与复现
流水线在 **Windows 11 + WSL2 (Ubuntu 24.04) + RTX 5070 (8GB VRAM) + 32GB RAM** 环境下验证通过：

```bash
# 1. 安装依赖（WSL2 训练环境需额外安装对应 CUDA 版本的 PyTorch 与 unsloth）
pip install -r requirements.txt

# 2. 运行自动化微调、GGUF 导出与本机验收（仓库已内置 pathways_train.jsonl，可直接训练）
.\run_local.ps1
```

---

## 开源协议与声明

* 本仓库源码与自建训练数据集均基于 [Apache License 2.0](LICENSE) 协议开源。
* 模型底座基于 Google **Gemma 4 E4B**，权重分发与衍生使用需同时遵守 [Gemma Terms of Use](https://ai.google.dev/gemma/terms)。